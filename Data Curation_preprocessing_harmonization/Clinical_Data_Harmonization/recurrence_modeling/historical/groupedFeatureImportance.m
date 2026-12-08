function [permRankTbl, coefRankTbl] = groupedFeatureImportance(mdl, X, y, featureNames, varargin)
% groupedFeatureImportance  Permutation- and coefficient-based feature
% importance, grouped by base variable name (i.e. one-hot dummy columns
% belonging to the same categorical predictor are treated as a single
% group and permuted/aggregated together).
%
%   [permRankTbl, coefRankTbl] = groupedFeatureImportance(mdl, X, y, featureNames)
%   [permRankTbl, coefRankTbl] = groupedFeatureImportance(..., 'Metric','AUC', ...
%                                       'NumRepeats',20, 'Seed',42)
%
% INPUTS
%   mdl          - trained classification model with a predict(mdl, X)
%                  method returning [label, score], where score(:,2) is
%                  the predicted probability of the positive class (as
%                  produced by fitclinear/fitcdiscr/etc.)
%   X            - numeric design matrix (N x P), columns aligned with
%                  featureNames
%   y            - outcome vector (N x 1), values in {0,1}
%   featureNames - P x 1 string array of column names for X. Dummy
%                  columns created from a categorical variable are
%                  expected to be named "<GroupName>__<Category>"
%                  (double underscore separator), matching the output of
%                  local_tablesToAlignedDesignMatrices in the main
%                  script. Columns with no "__" are treated as their own
%                  singleton group.
%
% NAME-VALUE ARGS
%   'Metric'     - 'AUC' (default). Only AUC is currently implemented;
%                  other values throw an error so silent misuse is
%                  avoided.
%   'NumRepeats' - number of independent random permutations per group
%                  to average over (default 20). Permutation importance
%                  is noisy for a single shuffle, so repeats reduce
%                  variance in the estimate.
%   'Seed'       - seed for the random number generator, for
%                  reproducibility (default: leave global rng state
%                  untouched).
%
% OUTPUTS
%   permRankTbl  - table with columns:
%                    FeatureGroup          (string)
%                    NumTerms              (double) - number of one-hot
%                                           columns belonging to the group
%                    PermImportance_Mean   (double) - mean drop in AUC
%                                           when the group's column(s)
%                                           are randomly permuted
%                                           together, relative to the
%                                           model's baseline AUC on the
%                                           unpermuted data
%                    PermImportance_Std    (double) - std of that drop
%                                           across NumRepeats shuffles
%   coefRankTbl  - table with columns:
%                    FeatureGroup          (string)
%                    NumTerms              (double)
%                    CoefImportance_Sum    (double) - sum of absolute
%                                           lasso coefficients (mdl.Beta)
%                                           across the group's columns
%
% NOTES
%   - Permutation importance shuffles all columns of a group TOGETHER
%     (row-wise, using the same permutation index across the group's
%     columns) so that a categorical predictor's one-hot structure is
%     preserved during the shuffle. Shuffling one-hot columns
%     independently would create rows with zero or multiple categories
%     "active" at once, which does not correspond to any real
%     observation and would bias the estimate.
%   - Higher PermImportance_Mean = more important (removing the
%     feature's real signal hurts predictive AUC more).
%   - This function assumes mdl supports MATLAB's standard
%     predict(mdl, X) -> [label, score] interface (fitclinear,
%     fitcdiscr, fitclogit, etc. all satisfy this).

    p = inputParser;
    addParameter(p, 'Metric', 'AUC');
    addParameter(p, 'NumRepeats', 20);
    addParameter(p, 'Seed', []);
    parse(p, varargin{:});

    metric     = p.Results.Metric;
    numRepeats = p.Results.NumRepeats;
    seedVal    = p.Results.Seed;

    if ~strcmpi(metric, 'AUC')
        error('groupedFeatureImportance:UnsupportedMetric', ...
            'Only ''AUC'' is currently supported as a Metric.');
    end

    if ~isempty(seedVal)
        rng(seedVal);
    end

    featureNames = string(featureNames(:));
    nFeat = numel(featureNames);

    if size(X,2) ~= nFeat
        error('groupedFeatureImportance:SizeMismatch', ...
            'Number of columns in X (%d) must match numel(featureNames) (%d).', ...
            size(X,2), nFeat);
    end

    %% ----------------- Determine groups -----------------
    groupOf = strings(nFeat,1);
    for i = 1:nFeat
        parts = split(featureNames(i), "__");
        groupOf(i) = parts(1);
    end

    groupNames = unique(groupOf, 'stable');
    nGroups = numel(groupNames);

    groupColIdx = cell(nGroups,1);
    numTerms    = zeros(nGroups,1);
    for g = 1:nGroups
        idx = find(groupOf == groupNames(g));
        groupColIdx{g} = idx;
        numTerms(g) = numel(idx);
    end

    %% ----------------- Baseline AUC -----------------
    [~, scoreBase] = predict(mdl, X);
    [~,~,~,aucBase] = perfcurve(y, scoreBase(:,2), 1);

    %% ----------------- Permutation importance -----------------
    n = size(X,1);
    permMean = zeros(nGroups,1);
    permStd  = zeros(nGroups,1);

    for g = 1:nGroups
        cols = groupColIdx{g};
        aucDrop = zeros(numRepeats,1);

        for r = 1:numRepeats
            Xp = X;
            permIdx = randperm(n);
            Xp(:,cols) = X(permIdx, cols);

            [~, scoreP] = predict(mdl, Xp);
            [~,~,~,aucP] = perfcurve(y, scoreP(:,2), 1);

            aucDrop(r) = aucBase - aucP;
        end

        permMean(g) = mean(aucDrop);
        permStd(g)  = std(aucDrop);
    end

    permRankTbl = table(groupNames, numTerms, permMean, permStd, ...
        'VariableNames', {'FeatureGroup','NumTerms','PermImportance_Mean','PermImportance_Std'});

    %% ----------------- Coefficient importance -----------------
    if isprop(mdl, 'Beta') || isfield(struct(mdl), 'Beta') %#ok<*ISFLD>
        beta = mdl.Beta;
    else
        error('groupedFeatureImportance:NoBeta', ...
            'Model does not expose a Beta property; cannot compute coefficient importance.');
    end

    beta = beta(:);
    if numel(beta) ~= nFeat
        error('groupedFeatureImportance:BetaSizeMismatch', ...
            'Number of model coefficients (%d) does not match numel(featureNames) (%d).', ...
            numel(beta), nFeat);
    end

    coefSum = zeros(nGroups,1);
    for g = 1:nGroups
        coefSum(g) = sum(abs(beta(groupColIdx{g})));
    end

    coefRankTbl = table(groupNames, numTerms, coefSum, ...
        'VariableNames', {'FeatureGroup','NumTerms','CoefImportance_Sum'});

end