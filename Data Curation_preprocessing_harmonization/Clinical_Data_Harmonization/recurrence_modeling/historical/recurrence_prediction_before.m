function recurrence_prediction_before(mainFile, rohitFile, outputDir)
%% Train on full MAIN dataset, test on full ROHIT dataset
%
% Outcome: event (0/1)
%
% Key behavior:
% - No repeated runs
% - No train/val/test split inside MAIN
% - Train on all MAIN samples
% - Test on all ROHIT samples
% - Handles different raw column order
% - Handles missing/non-overlapping columns between datasets
% - Uses training (MAIN) imputation and normalization, then applies to ROHIT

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

idCandidatesRohit  = ["StudyID","SequenceNumber","FacilityID"];
idCandidatesMain = ["VONDA_SASSIGNEDDEIDENTIFIEDNUMBER","SequenceNumber","FacilityID"];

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

Pmiss = 0.3;

%% ----------------- Read datasets -----------------
optsMain  = detectImportOptions(mainFile,  "Sheet", sheetNm);
optsRohit = detectImportOptions(rohitFile, "Sheet", sheetNm);

Tmain  = readtable(mainFile,  optsMain,  "Sheet", sheetNm);
Trohit = readtable(rohitFile, optsRohit, "Sheet", sheetNm);

%% ----------------- Remove males if possible -----------------
if ismember("Sex", string(Tmain.Properties.VariableNames))
    try
        Tmain(cell2mat(Tmain.Sex) == '1', :) = [];
    catch
        try
            Tmain(strcmp(string(Tmain.Sex), "1"), :) = [];
        catch
        end
    end
end

if ismember("Sex", string(Trohit.Properties.VariableNames))
    try
        Trohit(cell2mat(Trohit.Sex) == '1', :) = [];
    catch
        try
            Trohit(strcmp(string(Trohit.Sex), "1"), :) = [];
        catch
        end
    end
end

%% ----------------- Preprocess each dataset -----------------
[Tmain,  yMain,  idMainName]  = preprocessDataset(Tmain,  idCandidatesMain,  dropCols, colDx, colSurg);
[Trohit, yRohit, idRohitName] = preprocessDataset(Trohit, idCandidatesRohit, dropCols, colDx, colSurg);

fprintf("\nMAIN  N=%d | Events=%d | Non-events=%d\n", height(Tmain),  sum(yMain==1),  sum(yMain==0));
fprintf("ROHIT N=%d | Events=%d | Non-events=%d\n", height(Trohit), sum(yRohit==1), sum(yRohit==0));


%% ----------------- Selected predictors -----------------
colsToKeep1 = ["Hispanic_Broad",'Race_Broad','MaritalStatus_Broad','AgeAtDiagnosis', ...
    'Height_inches_','Weight_lbs_','TobaccoHistory_Desc','AlcoholHistory_Desc', ...
    'FamilyHistoryCA_Desc','Postmenopausal_Desc','AgeAtMenopause','Gravida', ...
    'Abortion','Para','PrimarySite_Desc','Laterality_Desc','Surgery_Broad', ...
    'Histology_Broad','Grade_Differentiation_Desc','MultiplicityCounter_Desc', ...
    'RegionalNodesPositive','BREAST_Her_2_Neu_Desc','BestSummaryStage_Desc', ...
    'x1stCoursePhaseITotalDose','x1stCoursePhaseIITotalDose', ...
    'x1stCourseRTRegDoseSumm_pre_2018_','BI_RADSScore','received_surgery', ...
    'days_dx_to_surg','T_grp','N_grp','M_grp','Stage_grp','received_chemo', ...
    'received_hormone','received_immunotherapy','received_other_rx', ...
    'received_palliative_care','received_RT','RT_duration_days','LymphovascularInvasion_Desc'];

colsToKeep2 = ["ODX_score_gpt","Ki67_gpt","ER_gpt","PR_gpt"];

desiredCols = [colsToKeep1 colsToKeep2];

% Keep predictors present in MAIN; ROHIT missing ones will be created later
mainAvail = intersect(desiredCols, string(Tmain.Properties.VariableNames), 'stable');
Xtbl_main = Tmain(:, mainAvail);

%% ----------------- Build ROHIT predictor table to match MAIN -----------------
Xtbl_rohit = table();
for i = 1:numel(mainAvail)
    v = mainAvail(i);
    if ismember(v, string(Trohit.Properties.VariableNames))
        Xtbl_rohit.(v) = Trohit.(v);
    else
        % create missing column of appropriate type based on MAIN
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
[Xmain, Xrohit, featureNames] = local_tablesToAlignedDesignMatrices(Xtbl_main, Xtbl_rohit);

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

%% ----------------- Train on ALL MAIN -----------------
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

[~, bestIdx] = max(auc_train_grid);
lam_f = lambdaGrid(bestIdx);

fprintf('\nSelected lambda (historical target-cohort training AUC): %.4f\n', lam_f);

mdl = fitclinear(Xmain, yMain, ...
    "Learner","logistic", ...
    "Regularization","lasso", ...
    "Lambda",lam_f, ...
    "Solver","sparsa", ...
    "ClassNames",[0 1]);

%% ----------------- Feature importance on source training set -----------------
[permRankTbl, coefRankTbl] = groupedFeatureImportance(mdl, Xmain, yMain, featureNames, ...
    'Metric','AUC', 'NumRepeats',20, 'Seed',42);

permRankTbl = sortrows(permRankTbl, 'PermImportance_Mean', 'descend')

%% ----------------- Evaluate -----------------
fprintf("\n=== MAIN (training set) ===\n");
auc_main = local_evaluateBinary(mdl, Xmain, yMain);

fprintf("\n=== ROHIT (external test set) ===\n");
auc_rohit = local_evaluateBinary(mdl, Xrohit, yRohit);

fprintf('AUC_MAIN  = %.4f\n', auc_main);
fprintf('AUC_ROHIT = %.4f\n', auc_rohit);

%% ----------------- Save -----------------
save(fullfile(outputDir, "main_train_rohit_test_model.mat"), ...
    "mdl","featureNames","permRankTbl","coefRankTbl", ...
    "auc_main","auc_rohit","lam_f","medVals","xmin","xmax","rangeVals", ...
    "isBinary","isContinuous","reportMain","reportRohit","idMainName","idRohitName");

writetable(permRankTbl, fullfile(outputDir, "perm_importance_rohit_test.xlsx"));
writetable(coefRankTbl, fullfile(outputDir, "coef_importance_rohit_test.xlsx"));

disp("Done. Saved model and importance tables.");

%% ================= Local helper functions =================

% Aggregate diagnostics only; results computed, never embedded.
summary = table(height(Tmain), height(Trohit), sum(yMain==1), sum(yRohit==1), ...
    width(Xtbl_main), size(Xmain,2), lam_f, auc_main, auc_rohit, ...
    'VariableNames', {'SourceN','TargetN','SourceEvents','TargetEvents', ...
    'RetainedPredictors','EncodedFeatures','Lambda','SourceAUC','TargetAUC'});
writetable(summary, fullfile(outputDir, "run_summary.csv"));
writetable(table(string(Xtbl_main.Properties.VariableNames(:)), 'VariableNames', {'Predictor'}), ...
    fullfile(outputDir, "retained_predictors.csv"));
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
    y = T.event;
    assert(all(ismember(unique(y(~isnan(y))), [0 1])), "'event' must be 0/1.");

    toDT = @(x) local_toDatetime_yyyymmdd(x);

    % -------- Dates --------
    if ismember(colDx, varNames)
        dxDT = toDT(T.(colDx));
    else
        dxDT = NaT(height(T),1);
    end

    if ismember(colSurg, varNames)
        surgDT = toDT(T.(colSurg));
    else
        surgDT = NaT(height(T),1);
    end

    T.received_surgery = ~isnat(surgDT);

    days_dx_to_surg = days(surgDT - dxDT);
    days_dx_to_surg(isnan(days_dx_to_surg) | isinf(days_dx_to_surg)) = NaN;
    days_dx_to_surg(~T.received_surgery) = -1;
    T.days_dx_to_surg = days_dx_to_surg;

    %% -------- AJCC grouped variables --------
    varNames = string(T.Properties.VariableNames);

    if all(ismember(["AJCCPathologicT","AJCCClinicalT"], varNames))
        T_T_raw = pickPathologic(T.AJCCPathologicT, T.AJCCClinicalT);
    else
        T_T_raw = repmat("UNK", height(T), 1);
    end

    if all(ismember(["AJCCPathologicN","AJCCClinicalN"], varNames))
        T_N_raw = pickPathologic(T.AJCCPathologicN, T.AJCCClinicalN);
    else
        T_N_raw = repmat("UNK", height(T), 1);
    end

    if all(ismember(["AJCCPathologicM","AJCCClinicalM"], varNames))
        T_M_raw = pickPathologic(T.AJCCPathologicM, T.AJCCClinicalM);
    else
        T_M_raw = repmat("UNK", height(T), 1);
    end

    if all(ismember(["AJCCPathologicStageGroup","AJCCClinicalStageGroup"], varNames))
        T_S_raw = pickPathologic(T.AJCCPathologicStageGroup, T.AJCCClinicalStageGroup);
    else
        T_S_raw = repmat("UNK", height(T), 1);
    end

    T.T_grp     = ajcc_group_codes(T_T_raw, "T");
    T.N_grp     = ajcc_group_codes(T_N_raw, "N");
    T.M_grp     = ajcc_group_codes(T_M_raw, "M");
    T.Stage_grp = ajcc_group_codes(T_S_raw, "Stage");

    rawAJCC = [ ...
        "AJCCClinicalT","AJCCClinicalN","AJCCClinicalM","AJCCClinicalStageGroup", ...
        "AJCCPathologicT","AJCCPathologicN","AJCCPathologicM","AJCCPathologicStageGroup"];
    rawAJCC = intersect(rawAJCC, string(T.Properties.VariableNames));
    if ~isempty(rawAJCC)
        T(:, rawAJCC) = [];
    end

    %% -------- Treatment indicators --------
    varNames = string(T.Properties.VariableNames);

    treatmentDateMap = {
        "x1stCourseChemotherapyDate",   "received_chemo";
        "x1stCourseHormoneRxDate",      "received_hormone";
        "x1stCourseImmunotherapyDate",  "received_immunotherapy";
        "x1stCourseOtherRxDate",        "received_other_rx";
        "x1stCoursePalliativeCareDate", "received_palliative_care";
    };

    for iMap = 1:size(treatmentDateMap,1)
        srcCol = treatmentDateMap{iMap,1};
        dstCol = treatmentDateMap{iMap,2};
        if ismember(srcCol, varNames)
            dt = toDT(T.(srcCol));
            T.(dstCol) = ~isnat(dt);
        else
            T.(dstCol) = false(height(T),1);
        end
    end

    % Convert remaining date-like fields to binary received_* indicators
    varNames = string(T.Properties.VariableNames);
    dateLike = contains(varNames, "Date", "IgnoreCase", true);

    excludeDateVars = unique([ ...
        dropCols, colDx, colSurg, ...
        "x1stCourseDateRadiationStarted","x1stCourseDateRadiationEnded" ]);

    dateVars = varNames(dateLike);
    dateVars = setdiff(dateVars, excludeDateVars, "stable");

    for k = 1:numel(dateVars)
        v = dateVars(k);
        dt = toDT(T.(v));
        newName = matlab.lang.makeValidName("received_" + v);
        if ~ismember(newName, string(T.Properties.VariableNames))
            T.(newName) = ~isnat(dt);
        end
    end

    % Radiation summary
    if ismember("x1stCourseDateRadiationStarted", varNames)
        rtStart = toDT(T.x1stCourseDateRadiationStarted);
        T.received_RT = ~isnat(rtStart);
    else
        rtStart = NaT(height(T),1);
        T.received_RT = false(height(T),1);
    end

    if ismember("x1stCourseDateRadiationEnded", varNames)
        rtEnd = toDT(T.x1stCourseDateRadiationEnded);
    else
        rtEnd = NaT(height(T),1);
    end

    rtDur = days(rtEnd - rtStart);
    rtDur(~T.received_RT) = -1;
    rtDur(rtDur < 0) = NaN;
    T.RT_duration_days = rtDur;

    %% -------- Broad variables --------
    if ismember("MaritalStatusAtDX_Desc", T.Properties.VariableNames)
        ms = string(T.MaritalStatusAtDX_Desc);
        ms = strtrim(ms);
        msLower = lower(ms);

        msBroad = strings(height(T),1);
        msBroad(:) = "Unknown";

        msBroad(startsWith(msLower, "married")) = "Married";
        msBroad(contains(msLower, "domestic") | contains(msLower, "partner")) = "Married";
        msBroad(startsWith(msLower, "single")) = "Single";
        msBroad(contains(msLower, "never married")) = "Single";
        msBroad(startsWith(msLower, "divorced"))  = "Widowed";
        msBroad(startsWith(msLower, "separated")) = "Widowed";
        msBroad(startsWith(msLower, "widowed"))   = "Widowed";
        msBroad(ismissing(ms) | ms=="") = "Unknown";

        T.MaritalStatus_Broad = categorical(msBroad, ["Married","Single","Widowed","Unknown"]);
    end

    if ismember("Race1_Desc", T.Properties.VariableNames)
        r = string(T.Race1_Desc);
        r = strtrim(r);
        rLower = lower(r);

        raceBroad = strings(height(T),1);
        raceBroad(:) = "Unknown";

        raceBroad(startsWith(rLower, "white")) = "White";
        raceBroad(contains(rLower, "black") | contains(rLower, "african")) = "Black";
        raceBroad(contains(rLower, "asian") | contains(rLower, "chinese") | ...
                  contains(rLower, "japanese") | contains(rLower, "filipino")) = "Asian";
        raceBroad(contains(rLower, "some other") | contains(rLower, "other")) = "Other";
        raceBroad(ismissing(r) | r=="") = "Unknown";

        T.Race_Broad = categorical(raceBroad, ["White","Black","Asian","Other","Unknown"]);
    end

    if ismember("Spanish_HispanicOrigin_Desc", T.Properties.VariableNames)
        h = string(T.Spanish_HispanicOrigin_Desc);
        h = strtrim(h);
        hLower = lower(h);

        hispBroad = strings(height(T),1);
        hispBroad(:) = "Unknown";

        hispBroad(contains(hLower, "not") & contains(hLower, "spanish")) = "Non-Hispanic";
        hispBroad(contains(hLower, "non") & contains(hLower, "hisp")) = "Non-Hispanic";
        hispBroad(contains(hLower, "hisp") | contains(hLower, "spanish")) = "Hispanic";
        hispBroad(contains(hLower, "unknown") | contains(hLower, "refused")) = "Unknown";
        hispBroad(ismissing(h) | h=="") = "Unknown";

        T.Hispanic_Broad = categorical(hispBroad, ["Hispanic","Non-Hispanic","Unknown"]);
    end

    if ismember("Histo_BehaviorICD_O_3_Desc", T.Properties.VariableNames)
        h = string(T.Histo_BehaviorICD_O_3_Desc);
        h = strtrim(h);

        broad = strings(height(T),1);
        broad(:) = "Unknown";

        dcis = [
            "Cribriform carcinoma in situ"
            "Ductal carcinoma in situ, solid type"
            "Intraductal carcinoma, noninfiltrating, NOS"
            "Intraductal carcinoma & lobular in situ"
            "Intraductal ca plus 2 or more subtypes"
            "Infiltrating lobular carcinoma and DCIS"
            "Infiltrating duct & lobular carcinoma in situ"
        ];

        lcis = [
            "LCIS, NOS"
            "Lobular carcinoma in situ, NOS"
        ];

        idc = [
            "Duct adenocarcinoma, NOS"
            "Duct carcinoma, NOS"
            "Ductal carcinoma, NOS"
            "Infiltrating duct adenocarcinoma"
            "Infiltrating duct carcinoma, NOS"
            "Invasive carcinoma of no special type (C50._)"
            "Invasive carcinoma, NST (C50._)"
        ];

        ilc = [
            "Infiltrating lobular carcinoma, NOS"
            "Lobular carcinoma, NOS"
            "Invasive lobular carcinoma (C50._)"
        ];

        mixedDL = [
            "Infiltrating duct and lobular carcinoma"
            "Lobular & ductal carcinoma"
        ];

        special = [
            "Adenocarcinoma with mixed subtypes"
            "Apocrine adenocarcinoma"
            "Infiltrating duct and mucinous carcinoma"
            "Infiltrating duct and tubular carcinoma"
            "Infiltrating duct and cribriform carcinoma"
            "Infiltrating duct mixed w/ other types of carcinoma"
            "Infiltrating lobular mixed w/ other types of carcinoma"
            "Intraductal papillary adenoca w/ invasion"
            "Mucinous adenocarcinoma"
            "Mucinous carcinoma"
            "Papillary carcinoma, NOS"
            "Tubular adenocarcinoma"
        ];

        otherMalig = ["Neoplasm, malignant"];

        broad(ismember(h, dcis))       = "DCIS/IS";
        broad(ismember(h, lcis))       = "LCIS";
        broad(ismember(h, idc))        = "IDC/Ductal invasive";
        broad(ismember(h, ilc))        = "ILC/Lobular invasive";
        broad(ismember(h, mixedDL))    = "Mixed ductal-lobular";
        broad(ismember(h, special))    = "Special invasive subtype";
        broad(ismember(h, otherMalig)) = "Other/Unspecified malignant";
        broad(ismissing(h) | h=="")    = "Unknown";

        T.Histology_Broad = categorical(broad, ...
            ["IDC/Ductal invasive","ILC/Lobular invasive","Mixed ductal-lobular", ...
             "DCIS/IS","LCIS","Special invasive subtype","Other/Unspecified malignant","Unknown"]);
    end

    if ismember("x1stCourseSurgPrimSiteSumm_Desc", T.Properties.VariableNames)
        s = string(T.x1stCourseSurgPrimSiteSumm_Desc);
        s = strtrim(s);

        broad = strings(height(T),1);
        broad(:) = "Unknown";

        noSurg = "None; no surgery of primary site; autopsy ONLY";
        reExcision = "Re-exc of the biopsy site for gross/micro residual disease";
        lumpectomy = "Lumpectomy or excisional biopsy";
        segmental = "Segmental mastectomy (incl wedge/quadrantectomy/tylectomy)";
        partialMast = [
            "Partial mastectomy, NOS; less than total mastectomy, NOS"
            "Partial mastectomy with nipple resection"
        ];
        totalSimple = [
            "Total (simple) mastectomy, NOS"
            "Total mastectomy w/out removal uninvolved contralateral breast"
            "Total mastectomy with removal uninvolved contralateral breast"
        ];
        subcutaneous = "Subcutaneous mastectomy";
        modRadical = [
            "Modified radical mastectomy"
            "MRM w/out removal of uninvolved contralateral breast"
            "MRM with removal of uninvolved contralateral breast"
        ];
        radical = [
            "Rad mastectomy w/ removal of uninvolved contralateral breast"
        ];
        mastectomyRecon = [
            "Code 41 w/reconstruction - Combined (tissue and implant)"
            "Code 41 w/reconstruction - Implant"
            "Code 41 w/reconstruction - Tissue"
            "Code 41 w/reconstruction, NOS"
            "Code 42 w/reconstruction - Combined (tissue and implant)"
            "Code 42 w/reconstruction - Implant"
            "Code 42 w/reconstruction - Tissue"
            "Code 42 w/reconstruction, NOS"
            "Code 51 w/reconstruction - Combined (tissue and implant)"
            "Code 51 w/reconstruction - Implant"
            "Code 51 w/reconstruction - Tissue"
            "Code 51 w/reconstruction, NOS"
            "Code 52 w/reconstruction - Implant"
            "Code 52 w/reconstruction - Tissue"
            "Code 62 w/reconstruction, NOS"
        ];

        broad(s == noSurg) = "No Surgery";
        broad(s == reExcision) = "Re-excision";
        broad(s == lumpectomy) = "BCS - Lumpectomy/Excision";
        broad(s == segmental)  = "BCS - Segmental";
        broad(ismember(s, partialMast)) = "BCS - Partial mastectomy";
        broad(ismember(s, totalSimple)) = "Mastectomy - Total/Simple";
        broad(s == subcutaneous) = "Mastectomy - Subcutaneous";
        broad(ismember(s, modRadical)) = "Mastectomy - Modified radical";
        broad(ismember(s, radical)) = "Mastectomy - Radical";
        broad(ismember(s, mastectomyRecon)) = "Mastectomy + Reconstruction";
        broad(ismissing(s) | s=="") = "Unknown";

        T.Surgery_Broad = categorical(broad, ...
            ["BCS - Lumpectomy/Excision","BCS - Segmental","BCS - Partial mastectomy", ...
             "Re-excision","Mastectomy - Total/Simple","Mastectomy - Subcutaneous", ...
             "Mastectomy - Modified radical","Mastectomy - Radical","Mastectomy + Reconstruction", ...
             "No Surgery","Unknown"]);
    end

    % ODX group from ODX_score_gpt
    if ismember("ODX_score_gpt", string(T.Properties.VariableNames))
        odx = T.ODX_score_gpt;
        if iscell(odx) || isstring(odx) || iscategorical(odx)
            odx = str2double(string(odx));
        end

        risk = strings(height(T),1);
        risk(isnan(odx)) = "Missing";
        risk(~isnan(odx) & odx <= 11) = "Low";
        risk(~isnan(odx) & odx >= 12 & odx <= 25) = "Intermediate";
        risk(~isnan(odx) & odx >= 26) = "High";

        T.ODX_riskGroup = categorical(risk, ["Low","Intermediate","High","Missing"], 'Ordinal', true);
    end

    % remove raw descriptive columns after grouping
    varsToRemove = ["MaritalStatusAtDX_Desc","Race1_Desc","x1stCourseSurgPrimSiteSumm_Desc", ...
                    "Histo_BehaviorICD_O_3_Desc","Spanish_HispanicOrigin_Desc"];
    varsToRemove = intersect(varsToRemove, string(T.Properties.VariableNames));
    if ~isempty(varsToRemove)
        T = removevars(T, varsToRemove);
    end
end

function Xtbl = applyMissingRules(Xtbl)
    Xtbl = standardizeMissing(Xtbl, [98 99 997 998 988 999 9999 99999 888888 999999]);
    Xtbl = standardizeMissing(Xtbl, {'Unknown'});
    Xtbl = standardizeMissing(Xtbl, {'UNKNOWN'});
    Xtbl = standardizeMissing(Xtbl, {'Unstaged, unknown, or u'});
    Xtbl = standardizeMissing(Xtbl, {'Unknown whether Spanish or n'});
    Xtbl = standardizeMissing(Xtbl, {'Unknown by patient'});
    Xtbl = standardizeMissing(Xtbl, {'Unknown/Indeterminate/Not me'});
end

function out = makeMissingLike(exampleVar, n)
    if isnumeric(exampleVar)
        out = nan(n,1);
    elseif islogical(exampleVar)
        out = false(n,1);
    elseif iscategorical(exampleVar)
        out = categorical(repmat(missing,n,1), categories(exampleVar));
    elseif isstring(exampleVar)
        out = strings(n,1);
        out(:) = missing;
    elseif iscell(exampleVar)
        out = cell(n,1);
        out(:) = {[]};
    else
        out = strings(n,1);
        out(:) = missing;
    end
end

function [X1, X2, featNames] = local_tablesToAlignedDesignMatrices(T1, T2)
% Build numeric matrices from two tables using T1 as training reference.
% Ensures categorical dummy columns match exactly.

    vars = string(T1.Properties.VariableNames);

    X1 = [];
    X2 = [];
    featNames = strings(0,1);

    for i = 1:numel(vars)
        v = vars(i);
        c1 = T1.(v);
        c2 = T2.(v);

        if iscell(c1), c1 = string(c1); end
        if iscell(c2), c2 = string(c2); end

        if isnumeric(c1) || islogical(c1)
            x1 = double(c1);
            x2 = double(c2);

            X1 = [X1, x1]; %#ok<AGROW>
            X2 = [X2, x2]; %#ok<AGROW>
            featNames = [featNames; v]; %#ok<AGROW>

        else
            s1 = string(c1);
            s2 = string(c2);

            s1(ismissing(s1) | strlength(strtrim(s1))==0) = "Missing";
            s2(ismissing(s2) | strlength(strtrim(s2))==0) = "Missing";

            cats = unique(s1, 'stable');
            if ~any(cats=="Missing")
                cats = [cats; "Missing"];
            end

            cat1 = categorical(s1, cats);
            cat2 = categorical(s2, cats);

            % unseen test categories -> Missing
            isU = isundefined(cat2);
            if any(isU)
                cat2(isU) = categorical("Missing", cats);
            end

            D1 = dummyvar(cat1);
            D2 = dummyvar(cat2);

            names = v + "__" + string(categories(cat1));

            X1 = [X1, D1]; %#ok<AGROW>
            X2 = [X2, D2]; %#ok<AGROW>
            featNames = [featNames; names]; %#ok<AGROW>
        end
    end
end

function [X, medVals] = local_imputeMissing_train(X)
    medVals = zeros(1,size(X,2));
    for j = 1:size(X,2)
        x = X(:,j);
        if any(isnan(x))
            med = median(x(~isnan(x)));
            if isempty(med) || isnan(med)
                med = 0;
            end
            x(isnan(x)) = med;
            X(:,j) = x;
            medVals(j) = med;
        else
            medVals(j) = median(x);
            if isnan(medVals(j))
                medVals(j) = 0;
            end
        end
    end
end

function X = local_imputeMissing_apply(X, medVals)
    for j = 1:size(X,2)
        x = X(:,j);
        if any(isnan(x))
            x(isnan(x)) = medVals(j);
            X(:,j) = x;
        end
    end
end

function auc = local_evaluateBinary(mdl, X, y)
    [pred, score] = predict(mdl, X);
    s = score(:,2);

    [~,~,~,auc] = perfcurve(y, s, 1);
    fprintf("AUC: %.3f\n", auc);

    tp = sum(pred==1 & y==1);
    tn = sum(pred==0 & y==0);
    fp = sum(pred==1 & y==0);
    fn = sum(pred==0 & y==1);

    acc  = (tp+tn) / numel(y);
    sens = tp / max(1,(tp+fn));
    spec = tn / max(1,(tn+fp));

    fprintf("Accuracy: %.3f | Sensitivity: %.3f | Specificity: %.3f\n", acc, sens, spec);
    fprintf("TP=%d, FP=%d, TN=%d, FN=%d\n", tp, fp, tn, fn);
end

function dt = local_toDatetime_yyyymmdd(x)
    n = numel(x);
    dt = NaT(n,1);

    if isdatetime(x)
        dt = x(:);
        return;
    end

    if istable(x)
        x = table2array(x);
    end

    if isnumeric(x)
        xv = x(:);
        miss = isnan(xv) | xv==0;
        dt(miss) = NaT;

        ok = ~miss;
        if any(ok)
            isExcelSerial = xv(ok) < 60000;
            isYYYYMMDD    = xv(ok) >= 19000101;
            dtIdx = find(ok);

            if any(isExcelSerial)
                try
                    dt(dtIdx(isExcelSerial)) = datetime(xv(dtIdx(isExcelSerial)), "ConvertFrom","excel");
                catch
                    dt(dtIdx(isExcelSerial)) = datetime(xv(dtIdx(isExcelSerial)) + datenum('1899-12-30'), "ConvertFrom","datenum");
                end
            end

            if any(isYYYYMMDD)
                xs = string(floor(xv(dtIdx(isYYYYMMDD))));
                dt(dtIdx(isYYYYMMDD)) = safeParseMany(xs);
            end

            other = ~(isExcelSerial | isYYYYMMDD);
            if any(other)
                xs = string(floor(xv(dtIdx(other))));
                dt(dtIdx(other)) = safeParseMany(xs);
            end
        end
        return;
    end

    if iscell(x) || ischar(x) || isstring(x) || iscategorical(x)
        xs = string(x(:));
        xs = strtrim(xs);

        low = lower(xs);
        isMiss = xs=="" | xs=="0" | low=="nan" | low=="na" | low=="n/a" | low=="null" | low=="none";
        xs(isMiss) = missing;

        ok = ~ismissing(xs);
        if any(ok)
            dt(ok) = safeParseMany(xs(ok));
        end
        return;
    end

    error("Unsupported date column type: %s", class(x));

    function dtOut = safeParseMany(strs)
        strs = string(strs(:));
        dtOut = NaT(numel(strs),1);

        strs = strtrim(strs);
        strs = regexprep(strs, '\.0$', '');

        is8 = ~ismissing(strs) & ~cellfun(@isempty, regexp(cellstr(strs), '^\d{8}$', 'once'));
        if any(is8)
            s8 = strs(is8);
            yy = str2double(extractBetween(s8, 1, 4));
            mm = str2double(extractBetween(s8, 5, 6));
            dd = str2double(extractBetween(s8, 7, 8));
            valid = ~isnan(yy) & ~isnan(mm) & ~isnan(dd) & (mm>=1 & mm<=12) & (dd>=1 & dd<=31);

            tmp = NaT(numel(s8),1);
            vIdx = find(valid);
            for ii = 1:numel(vIdx)
                try
                    tmp(vIdx(ii)) = datetime(s8(vIdx(ii)), "InputFormat","yyyyMMdd", "Format","yyyy-MM-dd");
                catch
                    tmp(vIdx(ii)) = NaT;
                end
            end
            dtOut(is8) = tmp;
        end

        isYMDdash = ~ismissing(strs) & ~cellfun(@isempty, regexp(cellstr(strs), '^\d{4}-\d{1,2}-\d{1,2}$', 'once'));
        if any(isYMDdash)
            idx = find(isYMDdash);
            for ii = 1:numel(idx)
                try
                    dtOut(idx(ii)) = datetime(strs(idx(ii)), "InputFormat","yyyy-MM-dd", "Format","yyyy-MM-dd");
                catch
                    dtOut(idx(ii)) = NaT;
                end
            end
        end

        isMDY = ~ismissing(strs) & ~cellfun(@isempty, regexp(cellstr(strs), '^\d{1,2}/\d{1,2}/\d{4}$', 'once'));
        if any(isMDY)
            idx = find(isMDY);
            for ii = 1:numel(idx)
                try
                    dtOut(idx(ii)) = datetime(strs(idx(ii)), "InputFormat","MM/dd/yyyy", "Format","yyyy-MM-dd");
                catch
                    dtOut(idx(ii)) = NaT;
                end
            end
        end

        still = isnat(dtOut) & ~ismissing(strs);
        if any(still)
            digitsOnly = regexprep(strs(still), '[^\d]', '');
            is8b = ~cellfun(@isempty, regexp(cellstr(digitsOnly), '^\d{8}$', 'once'));

            tmp = NaT(sum(still),1);
            idxStill = find(still);
            idx8 = find(is8b);

            for ii = 1:numel(idx8)
                try
                    tmp(idx8(ii)) = datetime(digitsOnly(idx8(ii)), "InputFormat","yyyyMMdd", "Format","yyyy-MM-dd");
                catch
                    tmp(idx8(ii)) = NaT;
                end
            end
            dtOut(idxStill) = tmp;
        end
    end
end

function out = pickPathologic(pathVar, clinVar)
    pathVar = string(pathVar);
    clinVar = string(clinVar);
    isMissingPath = ismissing(pathVar) | pathVar=="" | lower(pathVar)=="nan";
    out = pathVar;
    out(isMissingPath) = clinVar(isMissingPath);
end

function grp = ajcc_group_codes(x, kind)
    x = upper(strtrim(string(x)));
    x(ismissing(x) | x=="" | x=="NA") = "UNK";

    n = numel(x);
    grp = strings(n,1);
    grp(:) = "Unknown";

    num = nan(n,1);
    for i = 1:n
        tok = regexp(x(i), '\d+', 'match');
        if ~isempty(tok)
            num(i) = str2double(tok{1});
        end
    end

    switch upper(kind)
        case "T"
            isEarly = contains(x,"IS") | num==0 | num==1;
            isInter = num==2;
            isAdv   = num>=3;
            grp(isEarly) = "Early_T";
            grp(isInter) = "Intermediate_T";
            grp(isAdv)   = "Advanced_T";

        case "N"
            grp(num==0) = "N0";
            grp(num==1) = "Low_Nodal";
            grp(num>=2) = "High_Nodal";

        case "M"
            grp(num==0) = "No_Metastasis";
            grp(num>=1) = "Metastatic";

        case "STAGE"
            grp(num==0 | num==1) = "Early";
            grp(num==2) = "Intermediate";
            grp(num>=3) = "Advanced";
    end

    grp(contains(x,"X") | x=="UNK") = "Unknown";
    grp = categorical(grp);
end

function [Xtbl2, report] = convertConvertibleVarsToNumeric(Xtbl)
    Xtbl2 = Xtbl;

    nVars = width(Xtbl2);
    names = Xtbl2.Properties.VariableNames;

    converted = false(nVars,1);
    reason    = strings(nVars,1);
    nNaN_bef  = zeros(nVars,1);
    nNaN_aft  = zeros(nVars,1);
    class_bef = strings(nVars,1);
    class_aft = strings(nVars,1);

    maxNewNaNFrac = 0.10;

    for j = 1:nVars
        v = Xtbl2.(names{j});
        class_bef(j) = string(class(v));

        if isnumeric(v)
            nNaN_bef(j) = sum(isnan(v(:)));
            class_aft(j) = class_bef(j);
            reason(j) = "already numeric";
            continue
        end

        try
            s = toStringVector(v);
        catch
            reason(j) = "unsupported type";
            class_aft(j) = class_bef(j);
            continue
        end

        s = strtrim(s);
        s = replace(s, ",", "");
        s = replace(s, "%", "");
        s(s=="") = missing;

        num = str2double(s);

        nNaN_aft_tmp = sum(isnan(num));
        nMiss = sum(ismissing(s));
        newNaNs = max(0, nNaN_aft_tmp - nMiss);

        if numel(num) == 0
            reason(j) = "empty variable";
            class_aft(j) = class_bef(j);
            continue
        end

        newNaNFrac = newNaNs / numel(num);

        if all(isnan(num)) && ~all(ismissing(s))
            reason(j) = "not convertible (all NaN)";
            class_aft(j) = class_bef(j);
            continue
        end

        if newNaNFrac > maxNewNaNFrac
            reason(j) = "conversion introduces too many NaNs";
            class_aft(j) = class_bef(j);
            continue
        end

        Xtbl2.(names{j}) = num;
        converted(j) = true;
        reason(j) = "converted to double";
        nNaN_bef(j) = 0;
        nNaN_aft(j) = nNaN_aft_tmp;
        class_aft(j) = "double";
    end

    report = table(names(:), class_bef, class_aft, converted, reason, nNaN_bef, nNaN_aft, ...
        'VariableNames', {'Variable','ClassBefore','ClassAfter','Converted','Reason','NaNsBefore','NaNsAfter'});
end

function s = toStringVector(v)
    if isstring(v)
        s = v(:);
    elseif ischar(v)
        s = string(v);
    elseif iscell(v)
        s = strings(numel(v),1);
        for k = 1:numel(v)
            if isempty(v{k})
                s(k) = missing;
            else
                s(k) = string(v{k});
            end
        end
    elseif iscategorical(v)
        s = string(v(:));
    elseif islogical(v)
        s = string(double(v(:)));
    else
        error("Unsupported type: %s", class(v));
    end
end