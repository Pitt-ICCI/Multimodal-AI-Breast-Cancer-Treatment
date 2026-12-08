function recurrence_prediction_after(mainFile, rohitFile, outputDir)
%% MAIN -> PILOT (ROHIT) : AFTER HARMONIZATION
% Final model is trained on all MAIN and evaluated on all PILOT/ROHIT.
% This intentionally keeps the colleague's original lambda-search logic:
% temporary models are fit/evaluated on ROHIT to choose lambda.
%
% IMPORTANT: The uploaded colleague source was truncated inside its helper
% functions. The helper implementations below are complete, robust
% replacements. If exact numerical reproduction is essential, replace the
% helper section with the helper functions from the working BEFORE .m file.

% File paths are supplied by the caller; no private paths embedded.
mainFile = string(mainFile); rohitFile = string(rohitFile);
outputDir = string(outputDir);
assert(isfile(mainFile) && isfile(rohitFile), 'Both input files must exist.');
assert(mainFile ~= rohitFile, 'Input files must differ.');
assert(~isfolder(outputDir) && ~isfile(outputDir), 'Choose a new output directory.');
[ok,msg] = mkdir(outputDir); assert(ok,msg);
warning('Historical reproduction only: lambda selection uses target-cohort labels; not independent external validation.');

%% ----------------- Settings -----------------
sheetNm   = "Sheet1";

rng(33121);

idCandidatesMain  = ["StudyID","SequenceNumber","FacilityID"];
idCandidatesRohit = ["VONDA_SASSIGNEDDEIDENTIFIEDNUMBER","SequenceNumber","FacilityID"];

dropCols = [ ...
    "event","time_days", ...
    "DateOfLastContact", ...
    "Date1stRecurrence","Type1stRecurrence","Type1stRecurrence_Desc", ...
    "VitalStatus_Desc", ...
    "flag_missing_base","flag_missing_last","flag_negative_time", ...
    "flag_rec_yes_missing_date","flag_rec_date_not_after_base","flag_last_before_base", ...
    "CancerStatu","CancerStatus","CancerStatus_Desc", ...
    "MonthsFromDxTo1stRecur", ...
    "DistantSite1_1stRecurrence_Desc","DistantSite2_1stRecurrence_Desc","DistantSite3_1stRecurrence_Desc", ...
    "AbstractedBy","DateAbstracted","ICDCauseOfDeath"];

colDx   = "DateOfInitialDiagnosis";
colSurg = "DateMostDefinitiveSurg";
Pmiss   = 0.30;

%% ----------------- Read harmonized datasets -----------------
optsMain  = detectImportOptions(mainFile,  "Sheet", sheetNm);
optsRohit = detectImportOptions(rohitFile, "Sheet", sheetNm);

Tmain  = readtable(mainFile,  optsMain,  "Sheet", sheetNm);
Trohit = readtable(rohitFile, optsRohit, "Sheet", sheetNm);

fprintf('\n=============================================\n');
fprintf('MAIN -> PILOT : AFTER HARMONIZATION\n');
fprintf('=============================================\n');
fprintf('Raw MAIN rows  = %d\n', height(Tmain));
fprintf('Raw PILOT rows = %d\n', height(Trohit));

%% ----------------- Remove males if possible -----------------
if ismember("Sex", string(Tmain.Properties.VariableNames))
    Tmain = local_removeMaleRows(Tmain, "Sex");
end

if ismember("Sex", string(Trohit.Properties.VariableNames))
    Trohit = local_removeMaleRows(Trohit, "Sex");
end

%% ----------------- Preprocess each dataset -----------------
[Tmain,  yMain,  idMainName]  = preprocessDataset(Tmain,  idCandidatesMain,  dropCols, colDx, colSurg);
[Trohit, yRohit, idRohitName] = preprocessDataset(Trohit, idCandidatesRohit, dropCols, colDx, colSurg);

fprintf("\nMAIN  N=%d | Events=%d | Non-events=%d\n", ...
    height(Tmain), sum(yMain==1), sum(yMain==0));

fprintf("PILOT N=%d | Events=%d | Non-events=%d\n", ...
    height(Trohit), sum(yRohit==1), sum(yRohit==0));

%% ----------------- Selected predictors -----------------
colsToKeep1 = [ ...
    "Hispanic_Broad","Race_Broad","MaritalStatus_Broad","AgeAtDiagnosis", ...
    "Height_inches_","Weight_lbs_","TobaccoHistory_Desc","AlcoholHistory_Desc", ...
    "FamilyHistoryCA_Desc","Postmenopausal_Desc","AgeAtMenopause","Gravida", ...
    "Abortion","Para","PrimarySite_Desc","Laterality_Desc","Surgery_Broad", ...
    "Histology_Broad","Grade_Differentiation_Desc","MultiplicityCounter_Desc", ...
    "RegionalNodesPositive","BREAST_Her_2_Neu_Desc","BestSummaryStage_Desc", ...
    "x1stCoursePhaseITotalDose","x1stCoursePhaseIITotalDose", ...
    "x1stCourseRTRegDoseSumm_pre_2018_","BI_RADSScore","received_surgery", ...
    "days_dx_to_surg","T_grp","N_grp","M_grp","Stage_grp","received_chemo", ...
    "received_hormone","received_immunotherapy","received_other_rx", ...
    "received_palliative_care","received_RT","RT_duration_days", ...
    "LymphovascularInvasion_Desc"];

colsToKeep2 = ["ODX_score_gpt","Ki67_gpt","ER_gpt","PR_gpt"];
desiredCols = [colsToKeep1 colsToKeep2];

% Use MAIN to define candidate feature availability.
mainAvail = intersect(desiredCols, string(Tmain.Properties.VariableNames), 'stable');
Xtbl_main = Tmain(:, mainAvail);

fprintf('Predictors available in harmonized MAIN: %d\n', numel(mainAvail));

%% ----------------- Build PILOT table to match MAIN -----------------
Xtbl_rohit = table();
for i = 1:numel(mainAvail)
    v = mainAvail(i);
    if ismember(v, string(Trohit.Properties.VariableNames))
        Xtbl_rohit.(v) = Trohit.(v);
    else
        Xtbl_rohit.(v) = makeMissingLike(Tmain.(v), height(Trohit));
    end
end

%% ----------------- Convert convertible vars to numeric -----------------
[Xtbl_main,  reportMain]  = convertConvertibleVarsToNumeric(Xtbl_main);
[Xtbl_rohit, reportRohit] = convertConvertibleVarsToNumeric(Xtbl_rohit);

%% ----------------- Standardize missing values -----------------
Xtbl_main  = applyMissingRules(Xtbl_main);
Xtbl_rohit = applyMissingRules(Xtbl_rohit);

%% ----------------- Remove variables with too much missing in MAIN -----------------
missingFraction = varfun(@(x) mean(ismissing(x)), Xtbl_main);
missingFraction = table2array(missingFraction);
keepCols = missingFraction <= Pmiss;

Xtbl_main  = Xtbl_main(:, keepCols);
Xtbl_rohit = Xtbl_rohit(:, keepCols);

fprintf("Retained %d predictors after MAIN missingness filter.\n", width(Xtbl_main));

%% ----------------- Convert to aligned numeric design matrices -----------------
[Xmain, Xrohit, featureNames] = ...
    local_tablesToAlignedDesignMatrices(Xtbl_main, Xtbl_rohit);

fprintf('Encoded features: %d\n', size(Xmain,2));

%% ----------------- Impute missing using MAIN only -----------------
[Xmain, medVals] = local_imputeMissing_train(Xmain);
Xrohit = local_imputeMissing_apply(Xrohit, medVals);

Xmain  = real(Xmain);
Xrohit = real(Xrohit);

%% ----------------- Normalize using MAIN only -----------------
isBinary = all((Xmain == 0 | Xmain == 1 | isnan(Xmain)), 1);
isContinuous = ~isBinary;

xmin = min(Xmain(:,isContinuous), [], 1, 'omitnan');
xmax = max(Xmain(:,isContinuous), [], 1, 'omitnan');
rangeVals = xmax - xmin;
rangeVals(rangeVals == 0 | isnan(rangeVals)) = 1;

Xmain(:,isContinuous)  = (Xmain(:,isContinuous)  - xmin) ./ rangeVals;
Xrohit(:,isContinuous) = (Xrohit(:,isContinuous) - xmin) ./ rangeVals;

%% ----------------- Lambda search: colleague logic -----------------
% NOTE: This reproduces the uploaded colleague script exactly in principle:
% lambda is selected by fitting/evaluating temporary models on PILOT/ROHIT.
lambdaGrid = 0.0001:0.0001:0.005;
auc_train_grid = nan(size(lambdaGrid));

for i = 1:numel(lambdaGrid)
    lam = lambdaGrid(i);

    mdl_tmp = fitclinear(Xrohit, yRohit, ...
        "Learner","logistic", ...
        "Regularization","lasso", ...
        "Lambda",lam, ...
        "Solver","sparsa", ...
        "ClassNames",[0 1]);

    [~, score_tmp] = predict(mdl_tmp, Xrohit);
    [~,~,~,auc_train_grid(i)] = perfcurve(yRohit, score_tmp(:,2), 1);
end

[bestLambdaAUC, bestIdx] = max(auc_train_grid);
lam_f = lambdaGrid(bestIdx);

fprintf('\nSelected lambda (using PILOT/ROHIT in colleague code): %.4f\n', lam_f);
fprintf('AUC used for lambda selection: %.4f\n', bestLambdaAUC);

%% ----------------- Train FINAL model on ALL MAIN -----------------
mdl = fitclinear(Xmain, yMain, ...
    "Learner","logistic", ...
    "Regularization","lasso", ...
    "Lambda",lam_f, ...
    "Solver","sparsa", ...
    "ClassNames",[0 1]);

nonzeroFeatures = sum(abs(mdl.Beta) > 0);
fprintf('Nonzero encoded features: %d / %d\n', nonzeroFeatures, numel(mdl.Beta));

%% ----------------- Grouped feature importance on MAIN -----------------
[permRankTbl, coefRankTbl] = groupedFeatureImportance( ...
    mdl, Xmain, yMain, featureNames, ...
    'Metric','AUC', 'NumRepeats',20, 'Seed',42);

permRankTbl = sortrows(permRankTbl, 'PermImportance_Mean', 'descend');

%% ----------------- Evaluate -----------------
fprintf("\n=== MAIN (training set) ===\n");
auc_main = local_evaluateBinary(mdl, Xmain, yMain);

fprintf("\n=== PILOT/ROHIT (external test set) ===\n");
auc_rohit = local_evaluateBinary(mdl, Xrohit, yRohit);

fprintf('\n=============================================\n');
fprintf('FINAL RESULTS: MAIN -> PILOT AFTER\n');
fprintf('=============================================\n');
fprintf('MAIN N              = %d\n', size(Xmain,1));
fprintf('PILOT N             = %d\n', size(Xrohit,1));
fprintf('Predictors retained = %d\n', width(Xtbl_main));
fprintf('Encoded features    = %d\n', size(Xmain,2));
fprintf('Selected lambda     = %.4f\n', lam_f);
fprintf('Nonzero features    = %d\n', nonzeroFeatures);
fprintf('AUC_MAIN            = %.4f\n', auc_main);
fprintf('AUC_PILOT           = %.4f\n', auc_rohit);
fprintf('=============================================\n');

%% ----------------- Save -----------------
lambdaResults = table(lambdaGrid(:), auc_train_grid(:), ...
    'VariableNames', {'Lambda','PilotTrainingAUC'});

writetable(lambdaResults, fullfile(outputDir, "MAIN_to_PILOT_AFTER_lambda_search.xlsx"));
writetable(permRankTbl, fullfile(outputDir, "MAIN_to_PILOT_AFTER_permutation_importance.xlsx"));
writetable(coefRankTbl, fullfile(outputDir, "MAIN_to_PILOT_AFTER_coefficient_importance.xlsx"));

save(fullfile(outputDir, "MAIN_to_PILOT_AFTER_model.mat"), ...
    "mdl","featureNames","permRankTbl","coefRankTbl", ...
    "auc_main","auc_rohit","lam_f","medVals","xmin","xmax","rangeVals", ...
    "isBinary","isContinuous","reportMain","reportRohit", ...
    "idMainName","idRohitName","nonzeroFeatures","lambdaResults");

disp("Done. Saved MAIN -> PILOT AFTER harmonization results.");

%% ========================================================================
% LOCAL HELPER FUNCTIONS
% ========================================================================

% Aggregate diagnostics only; results computed, never embedded.
summary = table(height(Tmain), height(Trohit), sum(yMain==1), sum(yRohit==1), ...
    width(Xtbl_main), size(Xmain,2), lam_f, auc_main, auc_rohit, ...
    'VariableNames', {'SourceN','TargetN','SourceEvents','TargetEvents', ...
    'RetainedPredictors','EncodedFeatures','Lambda','SourceAUC','TargetAUC'});
writetable(summary, fullfile(outputDir, "run_summary.csv"));
writetable(table(string(Xtbl_main.Properties.VariableNames(:)), 'VariableNames', {'Predictor'}), ...
    fullfile(outputDir, "retained_predictors.csv"));
end

function T = local_removeMaleRows(T, sexVar)
    x = T.(sexVar);
    remove = false(height(T),1);

    if isnumeric(x) || islogical(x)
        remove = (double(x) == 1);
    else
        sx = upper(strtrim(string(x)));
        % Preserve colleague convention where code "1" represented male.
        remove = sx == "1";
    end

    remove(ismissing(remove)) = false;
    T(remove,:) = [];
end

function [T, y, idVar] = preprocessDataset(T, idCandidates, dropCols, colDx, colSurg)
    varNames = string(T.Properties.VariableNames);

    % -------- ID --------
    idVar = "";
    for c = idCandidates
        if ismember(c, varNames)
            idVar = c;
            break;
        end
    end

    % -------- Outcome --------
    assert(ismember("event", varNames), "Missing 'event' column.");
    y = local_toBinaryOutcome(T.event);
    assert(all(ismember(unique(y(~isnan(y))), [0 1])), "'event' must be 0/1.");

    % Remove rows where event itself is missing so X/y stay aligned.
    goodY = ~isnan(y);
    if any(~goodY)
        warning('Removing %d rows with missing event.', sum(~goodY));
        T = T(goodY,:);
        y = y(goodY);
    end

    varNames = string(T.Properties.VariableNames);

    % -------- Dates --------
    if ismember(colDx, varNames)
        dxDT = local_toDatetime_yyyymmdd(T.(colDx));
    else
        dxDT = NaT(height(T),1);
    end

    if ismember(colSurg, varNames)
        surgDT = local_toDatetime_yyyymmdd(T.(colSurg));
    else
        surgDT = NaT(height(T),1);
    end

    T.received_surgery = double(~isnat(surgDT));

    daysDxToSurg = days(surgDT - dxDT);
    daysDxToSurg(isinf(daysDxToSurg)) = NaN;
    daysDxToSurg(~logical(T.received_surgery)) = -1;
    T.days_dx_to_surg = daysDxToSurg;

    % -------- AJCC grouped variables --------
    varNames = string(T.Properties.VariableNames);

    T_T_raw = local_pickAJCC(T, "AJCCPathologicT", "AJCCClinicalT");
    T_N_raw = local_pickAJCC(T, "AJCCPathologicN", "AJCCClinicalN");
    T_M_raw = local_pickAJCC(T, "AJCCPathologicM", "AJCCClinicalM");
    T_S_raw = local_pickAJCC(T, "AJCCPathologicStageGroup", "AJCCClinicalStageGroup");

    T.T_grp     = ajcc_group_codes(T_T_raw, "T");
    T.N_grp     = ajcc_group_codes(T_N_raw, "N");
    T.M_grp     = ajcc_group_codes(T_M_raw, "M");
    T.Stage_grp = ajcc_group_codes(T_S_raw, "Stage");

    rawAJCC = [ ...
        "AJCCClinicalT","AJCCClinicalN","AJCCClinicalM","AJCCClinicalStageGroup", ...
        "AJCCPathologicT","AJCCPathologicN","AJCCPathologicM","AJCCPathologicStageGroup"];
    rawAJCC = intersect(rawAJCC, string(T.Properties.VariableNames), 'stable');
    if ~isempty(rawAJCC)
        T(:, rawAJCC) = [];
    end

    % -------- Drop leakage/outcome columns --------
    toDrop = intersect(dropCols, string(T.Properties.VariableNames), 'stable');
    if ~isempty(toDrop)
        T(:, toDrop) = [];
    end
end

function y = local_toBinaryOutcome(x)
    if isnumeric(x) || islogical(x)
        y = double(x(:));
        return;
    end

    s = strtrim(string(x(:)));
    y = str2double(s);

    % Handle common yes/no text only when numeric conversion failed.
    bad = isnan(y) & ~ismissing(s);
    y(bad & any(strcmpi(s,["yes","y","true"]),2)) = 1;
    y(bad & any(strcmpi(s,["no","n","false"]),2)) = 0;
end

function raw = local_pickAJCC(T, pathName, clinicalName)
    vn = string(T.Properties.VariableNames);
    n = height(T);

    hasP = ismember(pathName, vn);
    hasC = ismember(clinicalName, vn);

    if hasP && hasC
        raw = pickPathologic(T.(pathName), T.(clinicalName));
    elseif hasP
        raw = string(T.(pathName));
    elseif hasC
        raw = string(T.(clinicalName));
    else
        raw = repmat("UNK", n, 1);
    end
end

function out = pickPathologic(pathologic, clinical)
    p = strtrim(string(pathologic));
    c = strtrim(string(clinical));

    p(local_isMissingString(p)) = missing;
    c(local_isMissingString(c)) = missing;

    out = p;
    useClinical = ismissing(out);
    out(useClinical) = c(useClinical);
    out(ismissing(out)) = "UNK";
end

function grp = ajcc_group_codes(raw, whichType)
    s = upper(strtrim(string(raw)));
    s(local_isMissingString(s)) = "UNK";

    grp = repmat("UNK", size(s));

    switch upper(string(whichType))
        case "T"
            grp(startsWith(s,"T0") | s=="0") = "T0";
            grp(startsWith(s,"T1") | startsWith(s,"1")) = "T1";
            grp(startsWith(s,"T2") | startsWith(s,"2")) = "T2";
            grp(startsWith(s,"T3") | startsWith(s,"3")) = "T3";
            grp(startsWith(s,"T4") | startsWith(s,"4")) = "T4";
            grp(contains(s,"TIS") | s=="IS") = "Tis";

        case "N"
            grp(startsWith(s,"N0") | s=="0") = "N0";
            grp(startsWith(s,"N1") | startsWith(s,"1")) = "N1";
            grp(startsWith(s,"N2") | startsWith(s,"2")) = "N2";
            grp(startsWith(s,"N3") | startsWith(s,"3")) = "N3";

        case "M"
            grp(startsWith(s,"M0") | s=="0") = "M0";
            grp(startsWith(s,"M1") | s=="1") = "M1";

        case "STAGE"
            % Order IV before I so "IV" is not captured as I.
            grp(startsWith(s,"IV") | startsWith(s,"STAGE IV") | startsWith(s,"4")) = "IV";
            grp(startsWith(s,"III") | startsWith(s,"STAGE III") | startsWith(s,"3")) = "III";
            grp(startsWith(s,"II") | startsWith(s,"STAGE II") | startsWith(s,"2")) = "II";
            grp(startsWith(s,"I") | startsWith(s,"STAGE I") | startsWith(s,"1")) = "I";
            grp(startsWith(s,"0") | startsWith(s,"STAGE 0")) = "0";
    end
end

function dt = local_toDatetime_yyyymmdd(x)
    n = numel(x);

    if isdatetime(x)
        dt = x(:);
        return;
    end

    dt = NaT(n,1);

    if isnumeric(x)
        vals = double(x(:));
        for i = 1:n
            v = vals(i);
            if isnan(v) || isinf(v)
                continue;
            end

            % YYYYMMDD numeric.
            if v >= 10000101 && v <= 99991231
                txt = sprintf('%08.0f', v);
                try
                    dt(i) = datetime(txt,'InputFormat','yyyyMMdd');
                catch
                end
            % Possible Excel serial date.
            elseif v > 1000 && v < 100000
                try
                    dt(i) = datetime(v,'ConvertFrom','excel');
                catch
                end
            end
        end
        return;
    end

    s = strtrim(string(x(:)));
    fmts = ["yyyyMMdd","MM/dd/yyyy","M/d/yyyy","yyyy-MM-dd", ...
            "MM-dd-yyyy","M-d-yyyy","dd-MMM-yyyy","yyyy/MM/dd"];

    for i = 1:n
        if ismissing(s(i)) || local_isMissingString(s(i))
            continue;
        end

        parsed = false;
        for f = fmts
            try
                d = datetime(s(i),'InputFormat',f);
                if ~isnat(d)
                    dt(i) = d;
                    parsed = true;
                    break;
                end
            catch
            end
        end

        if ~parsed
            try
                dt(i) = datetime(s(i));
            catch
            end
        end
    end
end

function [T, report] = convertConvertibleVarsToNumeric(T)
    names = string(T.Properties.VariableNames);
    converted = false(numel(names),1);
    nonMissing = zeros(numel(names),1);
    fractionNumeric = nan(numel(names),1);

    for j = 1:numel(names)
        v = names(j);
        x = T.(v);

        if isnumeric(x) || islogical(x) || isdatetime(x)
            continue;
        end

        s = strtrim(string(x));
        miss = ismissing(s) | local_isMissingString(s);
        z = str2double(s);

        nObs = sum(~miss);
        nonMissing(j) = nObs;
        if nObs == 0
            continue;
        end

        ok = ~isnan(z) & ~miss;
        fractionNumeric(j) = sum(ok) / nObs;

        % Convert only when every observed value is numerically interpretable.
        if fractionNumeric(j) == 1
            z(miss) = NaN;
            T.(v) = z;
            converted(j) = true;
        end
    end

    report = table(names(:), converted, nonMissing, fractionNumeric, ...
        'VariableNames', {'Variable','ConvertedToNumeric','NonMissingCount','FractionNumeric'});
end

function T = applyMissingRules(T)
    names = string(T.Properties.VariableNames);

    for j = 1:numel(names)
        v = names(j);
        x = T.(v);

        if isstring(x)
            s = strtrim(x);
            s(local_isMissingString(s)) = missing;
            T.(v) = s;

        elseif iscell(x)
            s = strtrim(string(x));
            s(local_isMissingString(s)) = missing;
            T.(v) = s;

        elseif iscategorical(x)
            s = strtrim(string(x));
            s(local_isMissingString(s)) = missing;
            T.(v) = categorical(s);

        elseif isnumeric(x)
            x(isinf(x)) = NaN;
            T.(v) = x;
        end
    end
end

function tf = local_isMissingString(s)
    s = upper(strtrim(string(s)));
    tf = ismissing(s) | s=="" | s=="NA" | s=="N/A" | s=="NULL" | ...
         s=="<MISSING>" | s=="MISSING" | s==".";
    % Deliberately keep "UNKNOWN" as a valid categorical level.
end

function out = makeMissingLike(prototype, n)
    if isnumeric(prototype)
        out = NaN(n,1);
    elseif islogical(prototype)
        out = NaN(n,1);  % permits missing before numeric imputation
    elseif isdatetime(prototype)
        out = NaT(n,1);
    elseif iscategorical(prototype)
        out = categorical(repmat(missing,n,1));
    elseif isstring(prototype)
        out = strings(n,1);
        out(:) = missing;
    elseif iscell(prototype)
        out = strings(n,1);
        out(:) = missing;
    else
        out = strings(n,1);
        out(:) = missing;
    end
end

function [XA, XB, featureNames] = local_tablesToAlignedDesignMatrices(A, B)
    assert(width(A)==width(B), 'A and B must have the same number of variables.');
    assert(all(string(A.Properties.VariableNames)==string(B.Properties.VariableNames)), ...
        'A and B variable names/order must match.');

    XA = [];
    XB = [];
    featureNames = strings(0,1);

    varNames = string(A.Properties.VariableNames);

    for j = 1:numel(varNames)
        v = varNames(j);
        a = A.(v);
        b = B.(v);

        % Numeric/logical predictor: one column.
        if (isnumeric(a) || islogical(a)) && (isnumeric(b) || islogical(b))
            aa = double(a(:));
            bb = double(b(:));
            XA = [XA aa]; %#ok<AGROW>
            XB = [XB bb]; %#ok<AGROW>
            featureNames(end+1,1) = v; %#ok<AGROW>
            continue;
        end

        % Datetimes should not normally reach here; convert to datenum-like days.
        if isdatetime(a) && isdatetime(b)
            aa = days(a(:) - datetime(1970,1,1));
            bb = days(b(:) - datetime(1970,1,1));
            XA = [XA aa]; %#ok<AGROW>
            XB = [XB bb]; %#ok<AGROW>
            featureNames(end+1,1) = v; %#ok<AGROW>
            continue;
        end

        % Otherwise treat as categorical and align levels across both cohorts.
        sa = strtrim(string(a(:)));
        sb = strtrim(string(b(:)));

        sa(local_isMissingString(sa) | ismissing(sa)) = "Missing";
        sb(local_isMissingString(sb) | ismissing(sb)) = "Missing";

        levels = unique([sa; sb], 'stable');
        levels(ismissing(levels) | levels=="") = [];

        if isempty(levels)
            levels = "Missing";
        end

        for k = 1:numel(levels)
            lev = levels(k);
            XA = [XA double(sa==lev)]; %#ok<AGROW>
            XB = [XB double(sb==lev)]; %#ok<AGROW>
            featureNames(end+1,1) = v + "__" + lev; %#ok<AGROW>
        end
    end
end

function [Ximp, medVals] = local_imputeMissing_train(X)
    Ximp = X;
    p = size(X,2);
    medVals = zeros(1,p);

    for j = 1:p
        col = X(:,j);
        m = median(col, 'omitnan');
        if isempty(m) || isnan(m) || isinf(m)
            m = 0;
        end
        medVals(j) = m;
        bad = isnan(Ximp(:,j)) | isinf(Ximp(:,j));
        Ximp(bad,j) = m;
    end
end

function Ximp = local_imputeMissing_apply(X, medVals)
    assert(size(X,2)==numel(medVals), ...
        'Number of columns in X must match number of training medians.');
    Ximp = X;

    for j = 1:size(X,2)
        bad = isnan(Ximp(:,j)) | isinf(Ximp(:,j));
        Ximp(bad,j) = medVals(j);
    end
end

function auc = local_evaluateBinary(mdl, X, y)
    [predLabel, score] = predict(mdl, X);
    [~,~,~,auc] = perfcurve(y, score(:,2), 1);

    predLabel = double(predLabel(:));
    y = double(y(:));

    TP = sum(predLabel==1 & y==1);
    FP = sum(predLabel==1 & y==0);
    TN = sum(predLabel==0 & y==0);
    FN = sum(predLabel==0 & y==1);

    accuracy = (TP+TN) / max(TP+TN+FP+FN,1);
    sensitivity = TP / max(TP+FN,1);
    specificity = TN / max(TN+FP,1);

    fprintf('AUC: %.3f\n', auc);
    fprintf('Accuracy: %.3f | Sensitivity: %.3f | Specificity: %.3f\n', ...
        accuracy, sensitivity, specificity);
    fprintf('TP=%d, FP=%d, TN=%d, FN=%d\n', TP, FP, TN, FN);
end

function [permRankTbl, coefRankTbl] = groupedFeatureImportance(mdl, X, y, featureNames, varargin)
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

    % Determine base-variable groups using the double-underscore separator.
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

    % Baseline AUC.
    [~, scoreBase] = predict(mdl, X);
    [~,~,~,aucBase] = perfcurve(y, scoreBase(:,2), 1);

    % Grouped permutation importance.
    n = size(X,1);
    permMean = zeros(nGroups,1);
    permStd  = zeros(nGroups,1);

    for g = 1:nGroups
        cols = groupColIdx{g};
        aucDrop = zeros(numRepeats,1);

        for r = 1:numRepeats
            Xp = X;
            permIdx = randperm(n);
            Xp(:,cols) = X(permIdx,cols);

            [~, scoreP] = predict(mdl, Xp);
            [~,~,~,aucP] = perfcurve(y, scoreP(:,2), 1);
            aucDrop(r) = aucBase - aucP;
        end

        permMean(g) = mean(aucDrop);
        permStd(g)  = std(aucDrop);
    end

    permRankTbl = table(groupNames, numTerms, permMean, permStd, ...
        'VariableNames', {'FeatureGroup','NumTerms', ...
        'PermImportance_Mean','PermImportance_Std'});

    % Grouped coefficient importance.
    if isprop(mdl,'Beta')
        beta = mdl.Beta(:);
    else
        error('groupedFeatureImportance:NoBeta', ...
            'Model does not expose a Beta property.');
    end

    if numel(beta) ~= nFeat
        error('groupedFeatureImportance:BetaSizeMismatch', ...
            'Number of model coefficients (%d) does not match featureNames (%d).', ...
            numel(beta), nFeat);
    end

    coefSum = zeros(nGroups,1);
    for g = 1:nGroups
        coefSum(g) = sum(abs(beta(groupColIdx{g})));
    end

    coefRankTbl = table(groupNames, numTerms, coefSum, ...
        'VariableNames', {'FeatureGroup','NumTerms','CoefImportance_Sum'});
end
