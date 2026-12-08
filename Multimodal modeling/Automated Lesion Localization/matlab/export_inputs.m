function export_inputs(sourceCsv, outputDir, k)
%EXPORT_INPUTS Export paired lesion patches from local CEM data.
% See docs/data.md for the source and output manifest formats.
arguments
    sourceCsv (1,1) string
    outputDir (1,1) string
    k (1,1) double {mustBeFinite,mustBeGreaterThan(k,0),mustBeLessThan(k,1)} = 0.2
end

pathColumns = ["le_cc","le_mlo","des_cc","des_mlo","mask_cc","mask_mlo"];
stringColumns = ["case_id","side",pathColumns];
numericColumns = ["clock","distance_cm","size_mm"];
opts = detectImportOptions(sourceCsv, 'TextType', 'string');
if ~all(ismember([stringColumns,numericColumns], string(opts.VariableNames)))
    error('ROI:ManifestColumns', 'The source CSV is missing required columns. See docs/data.md.');
end
opts = setvartype(opts, stringColumns, 'string');
opts = setvartype(opts, numericColumns, 'double');
cases = readtable(sourceCsv, opts);
if isempty(cases) || any(ismissing(cases(:,cellstr([stringColumns,numericColumns]))), 'all')
    error('ROI:ManifestValues', 'Provide at least one row and fill all required CSV cells.');
end
validID = ~cellfun(@isempty, regexp(cellstr(cases.case_id), '^[-A-Za-z0-9_]+$', 'once'));
if any(~validID) || ...
        numel(unique(lower(cases.case_id))) ~= height(cases)
    error('ROI:CaseID', 'Use unique case IDs consisting of letters, digits, underscores or hyphens.');
end
if any(~ismember(cases.side, ["L","R"])) || any(~ismember(cases.clock, 1:12)) || ...
        any(~isfinite(cases.distance_cm) | cases.distance_cm < 0) || ...
        any(~isfinite(cases.size_mm) | cases.size_mm <= 0)
    error('ROI:ManifestValues', 'Check the side and lesion descriptor values.');
end

sourceDir = fileparts(sourceCsv);
for name = pathColumns
    cases.(name) = arrayfun(@(p) resolve_input(p, sourceDir), cases.(name));
end
if isfolder(outputDir) || isfile(outputDir)
    error('ROI:ExistingOutput', 'Choose a new output directory.');
end
[ok, message] = mkdir(outputDir);
if ~ok
    error('ROI:OutputDirectory', '%s', message);
end

manifest = cases(:,'case_id');
views = ["cc","mlo"];
exposures = ["le","des"];
for view = views
    for exposure = exposures
        name = exposure + "_roi_" + view;
        [ok, message] = mkdir(fullfile(outputDir, name));
        if ~ok
            error('ROI:OutputDirectory', '%s', message);
        end
        manifest.(name) = strings(height(cases),1);
    end
end
geometry = table(repelem(cases.case_id,2,1), repmat(views',height(cases),1), ...
    repmat(k,2*height(cases),1), 'VariableNames', {'case_id','view','k'});
geometryNames = ["nipple_x","nipple_y","x_min","y_min","x_max","y_max", ...
    "corner1_x","corner1_y","corner2_x","corner2_y","corner3_x","corner3_y","corner4_x","corner4_y"];
geometry = [geometry, array2table(nan(height(geometry),numel(geometryNames)), ...
    'VariableNames',geometryNames)];

for row = 1:height(cases)
    item = cases(row,:);
    for viewIndex = 1:numel(views)
        view = views(viewIndex);
        leFile = item.("le_" + view);
        desFile = item.("des_" + view);
        le = dicomread(leFile);
        des = double(dicomread(desFile));
        if ~ismatrix(le) || ~ismatrix(des) || ~isequal(size(le), size(des))
            error('ROI:UnpairedImages', 'Case %s %s needs aligned single-frame LE and DES images.', item.case_id, upper(view));
        end
        leInfo = dicominfo(leFile);
        desInfo = dicominfo(desFile);
        if ~isfield(leInfo, 'PixelSpacing')
            error('ROI:PixelSpacing', 'Case %s %s is missing LE PixelSpacing.', item.case_id, upper(view));
        end
        maskFile = item.("mask_" + view);
        lib = load(maskFile, 'res');
        if ~isfield(lib, 'res') || ~isfield(lib.res, 'BreastMask') || ~ismatrix(lib.res.BreastMask)
            error('ROI:MaskFormat', 'LIBRA MAT input must contain a 2D res.BreastMask.');
        end
        mask = imresize(lib.res.BreastMask > 0.5, size(le), 'nearest');
        try
            [corners, nipple] = localize_roi(mask, double(leInfo.PixelSpacing(:))', item.side, upper(view), ...
                item.clock, item.distance_cm, item.size_mm, k);
        catch cause
            exception = MException('ROI:CaseFailed', 'ROI localization failed for case %s, view %s.', item.case_id, upper(view));
            throw(addCause(exception, cause));
        end
        % Enclose the MLO polygon in an axis-aligned rectangle before cropping.
        columns = max(1,floor(min(corners(:,1)))):min(size(le,2),ceil(max(corners(:,1))));
        rows = max(1,floor(min(corners(:,2)))):min(size(le,1),ceil(max(corners(:,2))));
        if isempty(rows) || isempty(columns)
            error('ROI:EmptyCrop', 'ROI falls outside the image for case %s, view %s.', item.case_id, upper(view));
        end
        geometry{2*(row-1)+viewIndex,geometryNames} = ...
            [nipple, columns(1), rows(1), columns(end), rows(end), reshape(corners',1,[])];
        if isfield(desInfo, 'WindowCenter') && isfield(desInfo, 'WindowWidth') && ...
                ~isempty(desInfo.WindowCenter) && ~isempty(desInfo.WindowWidth)
            center = double(desInfo.WindowCenter(1));
            width = double(desInfo.WindowWidth(1));
            if isfinite(center) && isfinite(width) && width > 0
                des = mat2gray(des, center + [-0.5,0.5]*width);
            end
        end
        for exposure = exposures
            image = le;
            if exposure == "des"
                image = des;
            end
            roiName = exposure + "_roi_" + view;
            manifest.(roiName)(row) = write_png(image(rows,columns), outputDir, roiName, item.case_id);
        end
    end
end
% Only publish a manifest after every case has all four patches.
writetable(geometry, fullfile(outputDir, 'roi_geometry.csv'));
writetable(manifest, fullfile(outputDir, 'patches.csv'));
end

function path = resolve_input(path, sourceDir)
if ~startsWith(path, ["/","\"]) && isempty(regexp(path, '^[A-Za-z]:', 'once'))
    path = fullfile(sourceDir, path);
end
if ~isfile(path)
    error('ROI:MissingInput', 'Missing input file: %s', path);
end
end

function path = write_png(image, outputDir, name, caseID)
path = name + "/" + caseID + ".png";
image = double(image);
if max(image(:)) == min(image(:))
    image = zeros(size(image));
end
imwrite(mat2gray(imresize(image, [224,224], 'bicubic')), fullfile(outputDir,path));
end
