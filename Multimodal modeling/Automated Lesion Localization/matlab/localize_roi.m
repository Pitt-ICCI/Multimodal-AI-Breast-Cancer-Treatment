function [corners, nipple, points] = localize_roi(mask, spacing, side, view, clock, distanceCm, sizeMm, k)
%LOCALIZE_ROI Estimate the four ROI corners in one-based [column, row] pixels.
% The construction follows manuscript Section 2.3 using physical distances.
% SPACING is DICOM PixelSpacing in [row, column] order, in mm/pixel.
arguments
    mask (:,:) logical
    spacing (1,2) double {mustBeFinite,mustBePositive}
    side (1,1) string {mustBeMember(side, ["L","R"])}
    view (1,1) string {mustBeMember(view, ["CC","MLO"])}
    clock (1,1) double {mustBeInteger,mustBeInRange(clock,1,12)}
    distanceCm (1,1) double {mustBeFinite,mustBeNonnegative}
    sizeMm (1,1) double {mustBeFinite,mustBePositive}
    k (1,1) double {mustBeFinite,mustBeGreaterThan(k,0),mustBeLessThan(k,1)} = 0.2
end

boundaries = bwboundaries(mask, 'noholes');
if isempty(boundaries)
    error('ROI:EmptyMask', 'The LIBRA breast mask is empty.');
end
[~, index] = max(cellfun(@(b) size(b,1), boundaries));
xy = double(fliplr(boundaries{index}));
if isequal(xy(1,:), xy(end,:))
    xy(end,:) = [];
end
if size(xy,1) < 5
    error('ROI:SmallMask', 'The breast contour has too few points.');
end

% Axes point toward the chest wall (u) and the lower image (v).
mmPerPixel = fliplr(spacing);
contour = xy .* mmPerPixel;
inward = 1;
if side == "L"
    inward = -1;
end
u = [inward, 0];
if view == "MLO"
    % Fit the chest-side edge in the upper part of the LIBRA contour.
    [rows, ~, rowGroup] = unique(contour(:,2));
    if side == "L"
        edge = accumarray(rowGroup, contour(:,1), [], @min);
    else
        edge = accumarray(rowGroup, contour(:,1), [], @max);
    end
    upper = rows <= rows(1) + 0.30 * (rows(end) - rows(1));
    if nnz(upper) < 2
        error('ROI:PectoralEdge', 'Cannot estimate the MLO pectoral direction.');
    end
    fit = polyfit(rows(upper), edge(upper), 1);
    u = inward * [1, -fit(1)];
    u = u / norm(u);
end
v = inward * [-u(2), u(1)];
axesUV = [u(:), v(:)];

nippleIndex = curvature_nipple(contour, u, v);
origin = contour(nippleIndex,:);
nipple = xy(nippleIndex,:);
boundary = (contour - origin) * axesUV;
boundary(end+1,:) = boundary(1,:);

radius = 10*distanceCm + sizeMm/2;
smallRadius = (1-k)*radius;
largeRadius = (1+k)*radius;
small = circle_hits(boundary, smallRadius);
large = circle_hits(boundary, largeRadius);
chestU = midline_chest(boundary);
farU = min(largeRadius, chestU);

region = clock_region(side, view, clock);
if region == 0
    % The midline case spans both halves of the breast (Fig. 6).
    lowerSmall = nearest_outer(small, 1);
    upperLarge = nearest_outer(large, -1);
    lowerLarge = nearest_outer(large, 1);
    nearU = lowerSmall(1);
    topV = upperLarge(2);
    bottomV = lowerLarge(2);
    pointsUV = [upperLarge; lowerSmall; lowerLarge; farU, 0];
else
    outerLarge = nearest_outer(large, region);
    outerSmall = nearest_outer(small, region);
    nearU = outerSmall(1);
    topV = min(0, outerLarge(2));
    bottomV = max(0, outerLarge(2));
    pointsUV = [outerLarge; outerSmall; nearU, 0; farU, 0];
end
if nearU >= farU || topV >= bottomV
    error('ROI:InvalidRectangle', 'The descriptor geometry did not produce a nonempty ROI.');
end

cornersUV = [nearU, topV; farU, topV; farU, bottomV; nearU, bottomV];
corners = (cornersUV * axesUV' + origin) ./ mmPerPixel;
points = (pointsUV * axesUV' + origin) ./ mmPerPixel;
end

function index = curvature_nipple(contour, u, v)
% The archived nipple demo scored second differences along the contour.
% Measure the angle between nearby contour chords along the anterior edge.
halfWindow = max(1, min(12, round(0.005 * size(contour,1))));
previous = circshift(contour, halfWindow, 1);
next = circshift(contour, -halfWindow, 1);
incoming = contour - previous;
outgoing = next - contour;
crossProduct = incoming(:,1).*outgoing(:,2) - incoming(:,2).*outgoing(:,1);
turn = atan2(abs(crossProduct), sum(incoming.*outgoing,2));
direction = contour * u(:);
height = contour * v(:);
anterior = direction <= min(direction) + 0.15 * (max(direction)-min(direction));
central = abs(height - (min(height)+max(height))/2) <= 0.35 * (max(height)-min(height));
candidates = find(anterior & central);
if isempty(candidates)
    error('ROI:Nipple', 'No anterior contour points are available for nipple localization.');
end
[~, best] = max(turn(candidates));
index = candidates(best);
end

function region = clock_region(side, view, clock)
% The recovered CC code groups clock hours by inner/outer position.
% MLO uses the upper/lower grouping around the 3/9 midline.
if view == "CC"
    region = double(ismember(clock, [1,2,3,4,5])) - double(ismember(clock, [7,8,9,10,11]));
    if side == "L"
        region = -region;
    end
else
    region = double(ismember(clock, [4,5,6,7,8])) - double(ismember(clock, [10,11,12,1,2]));
end
end

function hits = circle_hits(boundary, radius)
% Intersect each closed contour segment with the circle analytically.
start = boundary(1:end-1,:);
delta = diff(boundary);
a = sum(delta.^2,2);
b = 2*sum(start.*delta,2);
c = sum(start.^2,2) - radius^2;
disc = b.^2 - 4*a.*c;
valid = a > 0 & disc >= 0;
start = start(valid,:);
delta = delta(valid,:);
roots = (-b(valid) + sqrt(disc(valid)).*[-1,1]) ./ (2*a(valid));
hits = zeros(0,2);
for i = 1:2
    fraction = roots(:,i);
    crosses = fraction >= 0 & fraction <= 1;
    hits = [hits; start(crosses,:) + fraction(crosses).*delta(crosses,:)]; %#ok<AGROW>
end
end

function point = nearest_outer(hits, region)
% Prefer the outer contour in the chosen half when the circle meets chest wall too.
hits = hits(hits(:,1) >= 0 & region*hits(:,2) > 0,:);
if isempty(hits)
    error('ROI:MissingIntersection', 'A lesion circle does not cross the contour in the selected region.');
end
[~, index] = min(hits(:,1));
point = hits(index,:);
end

function chestU = midline_chest(boundary)
start = boundary(1:end-1,:);
delta = diff(boundary);
fraction = -start(:,2)./delta(:,2);
u = start(:,1) + fraction.*delta(:,1);
crosses = fraction >= 0 & fraction <= 1 & u > 1e-8;
onLine = abs(boundary(:,2)) <= 1e-8 & boundary(:,1) > 1e-8;
chestU = max([u(crosses); boundary(onLine,1)]);
if isempty(chestU)
    error('ROI:ChestMidline', 'Cannot locate the chest-side boundary on the midline.');
end
end
