% Build the wfov_mswc_band3d_fullres compact-model folder
%{
    Puts the compact model's whole pupil-plane chain (epup, DMs, SPM) on
    PROPER's 982 px/pupil grid, so the MSWC SPM's pixel-scale grating is
    used as is instead of being aliased by resampling to ~296 px/pupil.
    The Lyot moves to the same grid too, so howfsc's FPM-out normalization
    (inorm) sees equal SPM and Lyot pdp (see 1d).

    Game Plan:
        1a. Copy wfov_mswc_band3d -> wfov_mswc_band3d_fullres, write native SPM
        1b. epup amplitude/phase upsampled by s (needs the Fourier resampler)
        1c. DM influence functions resampled ppact_d 13 -> 26
        1c-pad. Zero-pad them so the fast Jacobian works off-axis (2026-11-10)
        1d. Lyot amplitude/phase upsampled by s (added 2026-11-09)
        1e. howfsc_optical_model.yaml edits (pdp, DM registration, file names)
            Runs last: it checks that every file it names exists.

    Conventions:
        - FITS element order is the same in MATLAB and numpy/astropy:
          A(i,j) here is a[i-1, j-1] in Python. No transposes needed.
        - Array center: howfsc uses 0-based N//2, which is floor(N/2)+1 here.
        - Scale: the compact pupil is 298.875 px across in PROPER's
          convention (D = Y-axis diameter, pupil_diam_pix in
          roman_preflight.py), so s = 982/298.875.
%}
clc; clear;

%% Paths and constants

corgi_dir = "/Users/Zahra1/Documents/Stanford/Research/corgi-universe";
model_dir = fullfile(corgi_dir, "corgihowfsc", "corgihowfsc", "model");

src_band = fullfile(model_dir, 'wfov_mswc_band3d');
dst_band = fullfile(model_dir, 'wfov_mswc_band3d_fullres');
src_dh   = 'wfov_mswc_band3d_5x5lamD';
dst_dh   = 'wfov_mswc_band3d_fullres_5x5lamD';

proper_dir = fullfile(corgi_dir, "cgisim_cpp", "roman_preflight_proper", ...
                      "preflight_data", "spc_20200623_mswc");
% The SPM file corgisim's spc-mswc mode uses (roman_preflight.py, use_cvs = 0)
proper_spm_path = fullfile(proper_dir, 'SPM_SPC-20200623_982_rounded9_gray_rotated.fits');
% The Lyot stop it uses (same mode); only a cross-check in 1d, never written
proper_lyot_path = fullfile(proper_dir, 'LS_SPC-20200623_982_rotated.fits');

PROPER_PDP  = 982;       % px across the pupil (Y axis) in the PROPER files
COMPACT_PDP = 298.875;   % true compact pupil size in PROPER's convention (derived from "plotmasks.m" analysis)
SPM_ROT_K   = 1;         % expected rot90 k that takes PROPER's SPM to compact orientation
MIN_CORR_MARGIN = 0.1;   % best orientation must beat the runner-up by this much
% The old compact SPM (spm_mswc_amp.fits, generate_temporary_masks.m) is
% bilinear point samples of PROPER's SPM at 300 px across its 983 px array,
% i.e. 300*982/983 = 299.69 px/D: it matches those samples to 1e-4 mean |diff|
% (296.105, the pdp the old yaml gives it, is off by 0.06). Used only for the
% 1a figure, to put the old mask on its true lam/D scale.
OLD_SPM_PDP   = 300*982/983;
SPM_ZOOM_D    = [0.176, 0];  % zoom center (x, y) in pupil diameters: a patch with small dots
SPM_ZOOM_HW_D = 0.07;        % zoom half-width, pupil diameters

S = PROPER_PDP/COMPACT_PDP;  % upsampling factor, fine px per compact px (~3.2856)
% Fine grid width. The compact epup has a faint tail (~4% of its median
% amplitude) out to its 340 px border, so N must cover nearly all of it.
% 1116 is the largest even N whose window (1116/S = 339.7 compact px) stays
% inside the 340 px array, so nothing wraps around from the opposite edge.
EPUP_N = 1116;
MAX_POWER_OUTSIDE = 1e-6;  % max fraction of epup power outside the EPUP_N window
MAX_POWER_ERR     = 1e-5;  % max relative change in total epup power after rescaling
MAX_LEAK          = 1e-3;  % max fraction of SPM-open area over obscured epup
MAX_SYNTH_ERR     = 1e-10; % resampler round-trip error on a band-limited test field
FT_CHECK_LAMD     = 40;    % half-width (lam/D) of the coarse vs fine epup Fourier comparison
MAX_FT_ERR        = 1e-4;  % max |E_fine - E_coarse| / |E_coarse| peak within FT_CHECK_LAMD
% Max |E_fine| / peak beyond the coarse band (nothing new added). Fourier gives
% 9e-5 (leakage from the window edge), cubic interp2 2e-4, nearest 1e-3.
MAX_FT_OUT        = 1.5e-4;

PPACT_D_OLD    = 13;     % px per actuator in the existing influence-function files
PPACT_D_NEW    = 26;     % 2x: must be >= ppact_cx*S (~21.1), the fine-grid px per actuator
MAX_SPLINE_ERR = 1e-12;  % new vs old continuous influence function, relative to peak
% Largest off-axis source separation (lam/D at the yaml's lam, pdp = 982) whose
% fast Jacobian must be right. Sets the influence-function zero padding (1c-pad).
JAC_MAX_LAMD   = 150;

% Lyot (1d). Same 340 px source array as the epup, so the same N.
LYOT_N      = EPUP_N;
LYOT_BORDER = 10;        % px at the array border that must be zero (else it wraps)
LYOT_ROT_K  = 3;         % rot90 k that takes PROPER's LS file to compact orientation (measured)
MAX_LYOT_POWER_ERR   = 2e-5;  % sum |L|^2 / S^2 vs coarse; measured 7e-6 (window is 339.7 of 340 px)
MAX_LYOT_FT_OUT      = 3e-4;  % like MAX_FT_OUT; measured 1.4e-4 (sharper edges than the epup)
MAX_LYOT_PROPER_DIFF = 0.05;  % mean |amp - PROPER| / mean at LYOT_ROT_K; measured 0.026, other k >= 0.21

%% 1a. Copy the band3d model folder, renaming mode-specific files

if isfolder(dst_band)
    error('build:exists', '%s already exists; delete it to rebuild', dst_band);
end
copyfile(src_band, dst_band);
movefile(fullfile(dst_band, src_dh), fullfile(dst_band, dst_dh));
movefile(fullfile(dst_band, 'hconf_wfov_mswc_band3d.yaml'), ...
         fullfile(dst_band, 'hconf_wfov_mswc_band3d_fullres.yaml'));
movefile(fullfile(dst_band, dst_dh, 'cstrat_wfov_mswc_band3d.yaml'), ...
         fullfile(dst_band, dst_dh, 'cstrat_wfov_mswc_band3d_fullres.yaml'));

%% 1a. Native SPM: rotate into the compact orientation, no resampling, no padding
% howfsc's applymask zero-pads the SPM onto the (larger) epup grid center to
% center, and PROPER's center (492 here, 491 0-based) is howfsc's N//2.

spm_proper = fitsread(proper_spm_path);

% The SPM is L-R symmetric, which is why rot90(.,1) and a transpose agree
if ~isequal(spm_proper, fliplr(spm_proper))
    error('build:spmSymmetry', 'PROPER SPM is no longer L-R symmetric; recheck orientation');
end

% Orientation: compare each 90 deg rotation, crudely downsampled to the
% compact grid, against the compact model's own (non-MSWC) SPM. It ships with
% the compact model, already aligned with its epup; the MSWC compact SPM was
% generated by us, so it isn't an independent reference.
spm_compact_ref = fitsread(fullfile(src_band, 'any', 'spm_amp.fits'));
corr_k = zeros(1, 4);
for k = 0:3
    spm_coarse = downsample_to_compact(rot90(spm_proper, k), size(spm_compact_ref, 1), ...
                                       PROPER_PDP/COMPACT_PDP);
    c = corrcoef(spm_coarse(:), spm_compact_ref(:));
    corr_k(k+1) = c(1, 2);
end
fprintf('SPM orientation correlation vs compact SPM, k = 0..3: %s\n', mat2str(corr_k, 3));

[corr_sorted, order] = sort(corr_k, 'descend');
if order(1) - 1 ~= SPM_ROT_K || corr_sorted(1) - corr_sorted(2) < MIN_CORR_MARGIN
    error('build:spmOrientation', ...
          'Best SPM orientation is k = %d (margin %.3f); expected k = %d with margin >= %.2f', ...
          order(1) - 1, corr_sorted(1) - corr_sorted(2), SPM_ROT_K, MIN_CORR_MARGIN);
end

spm = rot90(spm_proper, SPM_ROT_K);

% Figure: why the SPM is the one mask that must stay native. It is binary with
% pixel-scale structure (small dots, thin edges), so its spectrum runs out to
% the fine grid's limit (+/-491 lam/D). Point-sampling it at ~300 px/D, as the
% old compact SPM did, keeps only +/-150 lam/D; everything beyond folds back
% inside that band. The coarse mask is then a different mask, diffracting
% light (including what its grating sends to the super-Nyquist region) to the
% wrong places. The aliasing is in the mask itself, before any propagation.
% Layout (3 x 4, cuts double wide): row 1, both masks in their own pixels and
% the center row in pupil diameters; row 2, the same small patch zoomed on both
% grids and the fraction of spectral power outside a box of half-width F;
% row 3, |FFT|^2 of each array on its own natural grid (common lam/D axes, so
% the different extents show) and a cut along u.
spm_old = fitsread(fullfile(src_band, 'any', 'spm_mswc_amp.fits'));
[I_so, f_so] = native_focal(spm_old, OLD_SPM_PDP);
[I_sf, f_sf] = native_focal(spm, PROPER_PDP);
spm_peak2 = I_sf(f_sf == 0, f_sf == 0);   % zero frequency: (open area in D^2)^2
[F_so, out_so] = box_power_outside(I_so, f_so, 1);
[F_sf, out_sf] = box_power_outside(I_sf, f_sf, 1);
fprintf('Native SPM spectral power beyond the old compact band (+/-%.1f lam/D): %.3f of total\n', ...
        OLD_SPM_PDP/2, interp1(F_sf, out_sf, OLD_SPM_PDP/2));

figure('Name', 'SPM: native vs old compact');
tl = tiledlayout(3, 4, 'TileSpacing', 'compact', 'Padding', 'loose');
title(tl, sprintf('SPM: old compact (%.2f px/D) vs native PROPER (%g px/D)', OLD_SPM_PDP, PROPER_PDP));
xo = (1:size(spm_old, 1)) - (floor(size(spm_old, 1)/2) + 1);
xs = (1:size(spm, 1)) - (floor(size(spm, 1)/2) + 1);
nexttile(1);
show_img(xo, spm_old, [0 1], 'old compact SPM', 'px');
nexttile(2);
show_img(xs, spm, [0 1], 'native SPM', 'px');
nexttile(3, [1 2]);
plot(xs/PROPER_PDP, spm(floor(end/2) + 1, :), '-', xo/OLD_SPM_PDP, spm_old(floor(end/2) + 1, :), 'o');
xlabel('x/D, center row');
ylabel('amplitude');
legend('native', 'old compact', 'Location', 'south');
title('Center row, amplitude');
grid on;
nexttile(5);
show_img(xo, spm_old, [0 1], sprintf('old compact, zoom (%.2f D square)', 2*SPM_ZOOM_HW_D), 'px');
zoom_to(SPM_ZOOM_D, SPM_ZOOM_HW_D, OLD_SPM_PDP);
nexttile(6);
show_img(xs, spm, [0 1], 'native, zoom (same square)', 'px');
zoom_to(SPM_ZOOM_D, SPM_ZOOM_HW_D, PROPER_PDP);
nexttile(7, [1 2]);
semilogy(F_so, out_so, '-', F_sf, out_sf, '--');
xline(OLD_SPM_PDP/2, ':', 'old band edge');
xlim([0 max(F_sf)]);
ylim([1e-6 1]);
xlabel('box half-width F (\lambda/D)');
ylabel('fraction of power outside');
legend('old compact', 'native', 'Location', 'southwest');
title('Mask spectral power outside |u|, |v| \leq F');
grid on;
focal_row(I_so, f_so, I_sf, f_sf, spm_peak2, [-9 0], 'old compact', 'native');
nexttile(11, [1 2]);
semilogy(f_so, I_so(f_so == 0, :)/spm_peak2, '-', f_sf, I_sf(f_sf == 0, :)/spm_peak2, '--');
xline([-1 1]*OLD_SPM_PDP/2, ':', 'old band edge');
xlim([min(f_sf) max(f_sf)]);
xlabel('u (\lambda/D), v = 0');
ylabel('intensity / peak');
legend('old compact', 'native', 'Location', 'southwest');
title('Mask spectrum, cut along u (each on its own FFT grid)');
grid on;

% SPM phase: the existing one is all zeros, so the new one is too
spm_ph_old = fitsread(fullfile(src_band, 'any', 'subband0', 'spm_ph.fits'));
if any(spm_ph_old(:) ~= 0)
    error('build:spmPhase', 'Existing spm_ph.fits is not all zeros; it needs resampling instead');
end
spm_ph = zeros(size(spm));

spm_amp_path = fullfile(dst_band, 'any', 'spm_mswc_amp_982.fits');
spm_ph_path  = fullfile(dst_band, 'any', 'subband0', 'spm_ph_982.fits');
% fitswrite(spm, spm_amp_path);
% fitswrite(spm_ph, spm_ph_path);

% Read back: must be bit-exact (no resampling happened anywhere)
if ~isequal(fitsread(spm_amp_path), rot90(spm_proper, SPM_ROT_K)) || ...
        ~isequal(size(fitsread(spm_amp_path)), [983 983]) || ...
        ~isequal(fitsread(spm_ph_path), zeros(983))
    error('build:spmWrite', 'Written SPM files do not match the PROPER SPM exactly');
end
fprintf('Wrote %s and %s (983x983, bit-exact)\n', spm_amp_path, spm_ph_path);

%% 1b. Fourier resampler self-test
% A tilted plane wave (106 cycles/pupil, about the off-axis star's tilt) times
% a smooth envelope that vanishes well inside the array is band-limited, so
% upsampling and downsampling it back must reproduce it to rounding error.

[xc, yc] = meshgrid((1:340) - 171);
synth = exp(-(hypot(xc, yc)/60).^4) .* exp(2i*pi*106/296.105*xc);
synth_err = max(abs(fourier_resample(fourier_resample(synth, S, 1118), 1/S, 340) - synth), [], 'all');
fprintf('Resampler round trip on a band-limited test field: %.2e\n', synth_err);
if synth_err > MAX_SYNTH_ERR
    error('build:resampler', 'Fourier resampler round trip error %.2e > %.0e', synth_err, MAX_SYNTH_ERR);
end

%% 1b. epup amplitude and phase on the fine grid
% Resample the complex field howfsc builds from these files, e = amp.*exp(1i*ph),
% not amp and ph separately: exp(1i*ph) is nonlinear, so the two differ, and
% epup_ph is truncated to 0 inside the amplitude roll-off (steps up to ~2.8 rad)
% that would Gibbs-ring into the pupil if ph were interpolated on its own.

epup_amp = fitsread(fullfile(src_band, 'any', 'epup_amp.fits'));
epup_ph  = fitsread(fullfile(src_band, 'any', 'subband0', 'epup_ph.fits'));
e_coarse = epup_amp .* exp(1i*epup_ph); % Building the complex field from the amp and phase

% Choice of EPUP_N: power left outside the window, from a generous grid
e_wide  = fourier_resample(e_coarse, S, 1118);
p_wide  = abs(e_wide).^2;
p_inner = sum(insert_centerd(p_wide, EPUP_N), 'all');
power_outside = 1 - p_inner/sum(p_wide, 'all');
fprintf('epup power outside the %d px window: %.2e\n', EPUP_N, power_outside);
if power_outside > MAX_POWER_OUTSIDE || EPUP_N/S > size(e_coarse, 1)
    error('build:epupN', 'EPUP_N = %d loses %.2e of the epup power or wraps the 340 px array', ...
          EPUP_N, power_outside);
end

e_fine = fourier_resample(e_coarse, S, EPUP_N);
% Interpolation keeps sample values, so total power grows by S^2; 1/S undoes it
amp_fine = abs(e_fine)/S;
ph_fine  = angle(e_fine);

power_err = sum(amp_fine.^2, 'all')/sum(epup_amp.^2, 'all') - 1;
fprintf('epup total power change after 1/S rescale: %.2e\n', power_err);
if abs(power_err) > MAX_POWER_ERR
    error('build:epupPower', 'epup power changed by %.2e (> %.0e)', power_err, MAX_POWER_ERR);
end

% Orientation vs the native SPM, on the same grid: the SPM's openings must sit
% on open pupil. The 180 deg rotated epup must fail clearly. (For an even
% EPUP_N, rot90(.,2) also shifts the center by 1 px; irrelevant at this margin.)
spm_fine = insert_centerd(fitsread(fullfile(dst_band, 'any', 'spm_mswc_amp_982.fits')), EPUP_N) > 0.5;
open_amp = median(amp_fine(amp_fine > 0.2*max(amp_fine(:))));
obscured = amp_fine < 0.5*open_amp;
leak     = nnz(spm_fine & obscured)/nnz(spm_fine);
leak_180 = nnz(spm_fine & rot90(obscured, 2))/nnz(spm_fine);
fprintf('SPM-open area over obscured epup: %.2e (epup rotated 180 deg: %.2e)\n', leak, leak_180);
if leak > MAX_LEAK || leak_180 < 10*MAX_LEAK
    error('build:epupOrientation', 'epup and SPM orientations do not match');
end

% For information: amplitude spread where the SPM is open, vs the original
coarse_open = epup_amp > 0.5*median(epup_amp(epup_amp > 0.2*max(epup_amp(:))));
fprintf(['epup amplitude / open median where SPM is open: %.3f to %.3f ', ...
         '(original epup, open region: %.3f to %.3f)\n'], ...
        min(amp_fine(spm_fine))/open_amp, max(amp_fine(spm_fine))/open_amp, ...
        min(epup_amp(coarse_open))/median(epup_amp(coarse_open)), ...
        max(epup_amp(coarse_open))/median(epup_amp(coarse_open)));

%% 1b. epup Fourier check: coarse and fine fields must have the same spectrum
% The fine epup should be the same continuous field, just sampled finer: the
% same Fourier transform inside the coarse band and nothing beyond it. FFT bins
% of the two grids don't line up (S isn't an integer), so both are evaluated
% with an MFT on common lam/D coordinates, the same step howfsc takes to the
% FPM. The fine field is rebuilt from what gets written, times S to undo the
% power rescale. Residual (~5e-5) is from the 1116 window not being exactly one
% 340 px period; a 1 px shift gives ~2e-3 and a wrong pdp ~2e-2.

e_written = S*amp_fine.*exp(1i*ph_fine);

% Images: |f| <= FT_CHECK_LAMD, 0.25 lam/D sampling
f_img = -FT_CHECK_LAMD:0.25:FT_CHECK_LAMD;
E_coarse = mft_lamd(e_coarse, COMPACT_PDP, f_img);
E_fine   = mft_lamd(e_written, PROPER_PDP, f_img);
E_peak   = abs(mft_lamd(e_coarse, COMPACT_PDP, 0));
ft_err   = max(abs(E_fine - E_coarse), [], 'all')/E_peak;

% Radial profiles: coarse out to its Nyquist (COMPACT_PDP/2 lam/D), fine beyond
f_nyq    = COMPACT_PDP/2;
f_prof   = -480:1:480;   % fine grid's own Nyquist is PROPER_PDP/2 = 491 lam/D
Ef_prof  = mft_lamd(e_written, PROPER_PDP, f_prof);
f_in     = f_prof(abs(f_prof) <= floor(f_nyq) - 4);   % stay clear of the coarse band edge
Ec_prof  = mft_lamd(e_coarse, COMPACT_PDP, f_in);
% The coarse band is a square (each axis to f_nyq), not a circle
[fu, fv] = meshgrid(f_prof);
ft_out   = max(abs(Ef_prof(max(abs(fu), abs(fv)) > f_nyq)))/E_peak;

fprintf('epup FT, |f| <= %g lam/D: max |E_fine - E_coarse| / peak = %.2e\n', FT_CHECK_LAMD, ft_err);
fprintf('epup FT beyond the coarse band (either axis > %.1f lam/D): max |E_fine| / peak = %.2e\n', ...
        f_nyq, ft_out);

% Figure (3 x 4, cuts double wide). Rows: amplitude, then phase: compact and
% fine each in its own pixels (same colour scale), and the center row in pupil
% diameters, files written (lines) against files read (circles). Bottom row:
% |FFT|^2 of each array on its own natural grid, on common lam/D axes: the fine
% grid reaches +/-490 lam/D instead of +/-149 but holds nothing new out there
% (the upsample adds no information; contrast the SPM in 1a), and a cut along u
% by MFT at the same points, with the coarse-vs-fine difference (ft_err above).
% The fine field is the written file times S (the file is scaled by 1/S to
% keep total power), so its values compare directly with the coarse field.
in_f   = ismember(f_prof, f_in);
ph_thr = 0.5*max(epup_amp(:));   % show phase only where the pupil is open
figure('Name', 'Epup');
tl = tiledlayout(3, 4, 'TileSpacing', 'compact', 'Padding', 'loose');
title(tl, sprintf('epup: compact (%g px/D) up-sampled to %g px/D', COMPACT_PDP, PROPER_PDP));
pupil_panels(epup_amp, epup_ph, abs(e_written), ph_fine, ph_thr, ' (file \times S)');
cut_pair(epup_amp, epup_ph, COMPACT_PDP, abs(e_written), ph_fine, PROPER_PDP, ph_thr);
[Ic_nat, fc_nat] = native_focal(e_coarse, COMPACT_PDP);
[If_nat, ff_nat] = native_focal(e_written, PROPER_PDP);
focal_row(Ic_nat, fc_nat, If_nat, ff_nat, E_peak^2, [-14 0], 'compact', 'fine');
nexttile(11, [1 2]);
semilogy(f_in,   abs(Ec_prof(f_in == 0, :)).^2/E_peak^2, ...
         f_prof, abs(Ef_prof(f_prof == 0, :)).^2/E_peak^2, '--', ...
         f_in,   abs(Ef_prof(f_prof == 0, in_f) - Ec_prof(f_in == 0, :)).^2/E_peak^2);
xline([-f_nyq f_nyq], ':', 'coarse Nyquist');
xlim([min(f_prof) max(f_prof)]);
xlabel('u (\lambda/D), v = 0');
ylabel('intensity / peak');
title('Spectrum, cut along u (MFT at the same points)');
legend('coarse', 'fine', '|fine - coarse|^2', 'Location', 'southwest');
grid on;

if ft_err > MAX_FT_ERR || ft_out > MAX_FT_OUT
    error('build:epupFT', 'epup Fourier mismatch %.2e (> %.0e) or out-of-band content %.2e (> %.0e)', ...
          ft_err, MAX_FT_ERR, ft_out, MAX_FT_OUT);
end

% epup_amp_path = fullfile(dst_band, 'any', 'epup_amp_982.fits');
% epup_ph_path  = fullfile(dst_band, 'any', 'subband0', 'epup_ph_982.fits');
% fitswrite(amp_fine, epup_amp_path);
% fitswrite(ph_fine, epup_ph_path);
% fprintf('Wrote %s and %s (%dx%d)\n', epup_amp_path, epup_ph_path, EPUP_N, EPUP_N);

%% 1c. DM influence functions: ppact_d 13 -> 26
% dmhtoph only downsamples the influence function (ppact_d >= ppact_cx), and on
% the fine grid ppact_cx ~ 21, so the files need 26 px per actuator.
% Resampled with the cubic spline dmhtoph itself uses (scipy
% RectBivariateSpline, k = 3, which matches MATLAB's not-a-knot 'spline' to
% rounding error). The 13 px knots are a subset of the 26 px ones, so the spline
% through the new samples is the same function: howfsc sees exactly the old
% continuous influence function, just sampled finer. (Fourier resampling
% would differ from it by up to ~6e-4 of the peak.) Heights are per unit poke,
% so the peak stays 1: no rescale, unlike the epup.
% The new files go in the shared model/dm1 and model/dm2 folders, next to the
% originals, under new names; existing files are never overwritten.

% Read the source model's yaml: 1d rewrites the copy, so this stays rerunnable
optics_yaml = fullfile(src_band, src_dh, 'howfsc_optical_model.yaml');
yaml_text   = fileread(optics_yaml);
inffn    = regexp(yaml_text, 'inffn:\s*(\S+)', 'tokens');
ppact_d  = regexp(yaml_text, 'ppact_d:\s*(\d+)', 'tokens');
ppact_c  = regexp(yaml_text, 'ppact_c[xy]:\s*(\S+)', 'tokens');
inffn    = cellfun(@(t) t{1}, inffn, 'UniformOutput', false);
ppact_d  = cellfun(@(t) str2double(t{1}), ppact_d);
ppact_c  = cellfun(@(t) str2double(t{1}), ppact_c);
if numel(inffn) ~= 2 || any(ppact_d ~= PPACT_D_OLD)
    error('build:dmYaml', 'Expected 2 DMs with ppact_d = %d in %s', PPACT_D_OLD, optics_yaml);
end
if PPACT_D_NEW < max(ppact_c)*S
    error('build:dmPpact', 'ppact_d = %d < fine-grid ppact_c = %.2f', PPACT_D_NEW, max(ppact_c)*S);
end
fprintf('Fine-grid px per actuator: %s (ppact_d = %d)\n', mat2str(ppact_c*S, 4), PPACT_D_NEW);

% Resample, check and plot only; the files are written in the next section,
% so this one can be rerun (for the figure) after they exist
up = PPACT_D_NEW/PPACT_D_OLD;
inf_new_all = cell(1, numel(inffn));
new_paths   = cell(1, numel(inffn));
% Figure, one row per DM: the original and new files, each in its own pixels
% (same colour scale), and the centre row in actuator pitches (px / ppact_d),
% the coordinate both files share
figure('Name', 'DM influence functions');
tl = tiledlayout(numel(inffn), 4, 'TileSpacing', 'compact', 'Padding', 'loose');
title(tl, sprintf('Influence functions, ppact\\_d %d -> %d', PPACT_D_OLD, PPACT_D_NEW));
for i = 1:numel(inffn)
    inf_path = fullfile(src_band, src_dh, inffn{i});
    [inf_dir, inf_name] = fileparts(inf_path);
    new_paths{i} = fullfile(inf_dir, sprintf('%s_ppact%d.fits', inf_name, PPACT_D_NEW));

    inf_old = fitsread(inf_path);
    n_old = size(inf_old, 1);
    c_old = floor(n_old/2) + 1;
    [pk, ip] = max(inf_old(:));
    if size(inf_old, 2) ~= n_old || mod(n_old, 2) ~= 1 || ip ~= sub2ind(size(inf_old), c_old, c_old)
        error('build:infShape', '%s is not odd and square with its peak at the center', inf_path);
    end

    % Positions in old px from the center; the new grid has every old sample
    n_new = up*(n_old - 1) + 1;   % 73 -> 145, stays odd
    x_old = (1:n_old) - c_old;
    x_new = ((1:n_new) - (floor(n_new/2) + 1))/up;
    inf_new = interp2(x_old, x_old', inf_old, x_new, x_new', 'spline');

    % The old samples are kept exactly, and the spline through the new samples
    % reproduces the old continuous function anywhere (checked off both grids)
    ongrid_err = max(abs(inf_new(1:up:end, 1:up:end) - inf_old), [], 'all')/pk;
    x_test = linspace(x_old(1) + 0.1, x_old(end) - 0.1, 997);
    spline_err = max(abs(interp2(x_new, x_new', inf_new, x_test, x_test', 'spline') - ...
                         interp2(x_old, x_old', inf_old, x_test, x_test', 'spline')), [], 'all')/pk;
    volume_err = (sum(inf_new, 'all')/PPACT_D_NEW^2)/(sum(inf_old, 'all')/PPACT_D_OLD^2) - 1;
    fprintf('DM%d %s: %dx%d -> %dx%d, on-grid err %.1e, spline err %.1e, volume change %.1e (info)\n', ...
            i, inf_name, n_old, n_old, n_new, n_new, ongrid_err, spline_err, volume_err);
    if ongrid_err > MAX_SPLINE_ERR || spline_err > MAX_SPLINE_ERR || mod(n_new, 2) ~= 1 || ...
            inf_new(floor(n_new/2) + 1, floor(n_new/2) + 1) ~= pk
        error('build:infResample', 'DM%d influence function resample failed its checks', i);
    end

    x_new_px = (1:n_new) - (floor(n_new/2) + 1);   % new file's own px
    inf_lim  = [min([inf_old(:); inf_new(:)]), pk];
    nexttile(4*i - 3);
    show_img(x_old, inf_old, inf_lim, sprintf('DM%d original, %d px/actuator', i, PPACT_D_OLD), 'pixels');
    nexttile(4*i - 2);
    show_img(x_new_px, inf_new, inf_lim, sprintf('DM%d new, %d px/actuator', i, PPACT_D_NEW), 'pixels');
    nexttile(4*i - 1, [1 2]);
    plot(x_new_px/PPACT_D_NEW, inf_new(floor(n_new/2) + 1, :), '-', ...
         x_old/PPACT_D_OLD, inf_old(c_old, :), 'o');
    xlabel('x (actuator pitches), center row');
    ylabel('height / peak');
    legend(sprintf('new, ppact\\_d %d (written)', PPACT_D_NEW), ...
           sprintf('original, ppact\\_d %d (read)', PPACT_D_OLD));
    title(sprintf('DM%d center row', i));
    grid on;

    inf_new_all{i} = inf_new;
end

%% 1c. Write the influence-function files
% Needs the section above in the same session (inf_new_all, new_paths).
% Existing files are never overwritten.
for i = 1:numel(new_paths)
    if isfile(new_paths{i})
        error('build:infExists', '%s already exists; delete it to rebuild', new_paths{i});
    end
end
for i = 1:numel(new_paths)
    fitswrite(inf_new_all{i}, new_paths{i});
    if ~isequal(fitsread(new_paths{i}), inf_new_all{i})
        error('build:infWrite', 'Written %s does not match', new_paths{i});
    end
    fprintf('Wrote %s\n', new_paths{i});
end

%% 1c-pad. Zero-pad the influence functions for off-axis fast Jacobians
% howfsc's fast Jacobian (calcjacs jacmethod='fast') propagates each poke
% DM1 -> DM2 -> back inside a window the size of the influence function
% (infMaster, dmhtoph_jac.py), trimming to it after each Fresnel step
% (proptodm_fast_jac, singlelambda.py). An off-axis source's light walks
% sideways by z*theta over the DM separation, so part of it leaves the window
% and is deleted. Padding the influence function with zeros enlarges the
% window without changing the DM surface (validated: dmhtoph changes by ~6e-5
% of peak, from its spline/rotation edge handling; V2 checks it).
% Needed per side, in fine pupil px:
%   walk   = JAC_MAX_LAMD * nMin/pdp   (nMin = lam*z*pixpermeter^2, howfsc's
%                                       fast FFT size; walk is linear in lam/D)
%   spread = nMin/ppact                (diffraction of actuator-scale detail)
% converted to design px (ppact_d per actuator) with the smaller of ppact_cx/cy.
% Reads the _ppact26 files written above; writes new _padNN files next to them.

[inf_pad, pad_info] = jac_inf_pad(fullfile(src_band, src_dh, 'howfsc_optical_model.yaml'), ...
                                  S, JAC_MAX_LAMD, PROPER_PDP, PPACT_D_NEW);
fprintf(['Fast Jacobian at %g lam/D: walk %.1f px + spread %.1f px = %.1f fine px per side\n' ...
         '  -> pad %d design px per side (FFT array nMin = %.1f px)\n'], ...
        JAC_MAX_LAMD, pad_info.walk, pad_info.spread, pad_info.walk + pad_info.spread, ...
        inf_pad, pad_info.nmin);

yaml_text = fileread(fullfile(src_band, src_dh, 'howfsc_optical_model.yaml'));
inffn = regexp(yaml_text, 'inffn:\s*(\S+)', 'tokens');
inffn = cellfun(@(t) t{1}, inffn, 'UniformOutput', false);
pad_all   = cell(1, numel(inffn));
pad_paths = cell(1, numel(inffn));
for i = 1:numel(inffn)
    [inf_dir, inf_name] = fileparts(fullfile(src_band, src_dh, inffn{i}));
    src_path = fullfile(inf_dir, sprintf('%s_ppact%d.fits', inf_name, PPACT_D_NEW));
    pad_paths{i} = fullfile(inf_dir, sprintf('%s_ppact%d_pad%d.fits', inf_name, PPACT_D_NEW, inf_pad));

    inf_src = fitsread(src_path);
    n_src = size(inf_src, 1);
    inf_padded = zeros(n_src + 2*inf_pad);
    inf_padded(inf_pad + (1:n_src), inf_pad + (1:n_src)) = inf_src;
    n_pad = size(inf_padded, 1);

    % Only zeros added, centre pixel kept (odd + even = odd, so the centre
    % shifts by exactly inf_pad), and still smaller than the DM (dmhtoph check)
    c_src = floor(n_src/2) + 1;
    c_pad = floor(n_pad/2) + 1;
    inner = inf_padded(inf_pad + (1:n_src), inf_pad + (1:n_src));
    outer = inf_padded;
    outer(inf_pad + (1:n_src), inf_pad + (1:n_src)) = 0;
    if ~isequal(inner, inf_src) || any(outer(:)) || mod(n_pad, 2) ~= 1 || ...
            inf_padded(c_pad, c_pad) ~= inf_src(c_src, c_src) || n_pad >= pad_info.nact*PPACT_D_NEW
        error('build:infPad', 'DM%d padded influence function failed its checks', i);
    end
    % howfsc's fast window (infMaster) is about n_pad*ppact_c/ppact_d; above
    % nMin it, not nMin, sets the FFT size, so the fast Jacobian gets slower
    win_px = n_pad*max(pad_info.ppact_c)/PPACT_D_NEW;
    fprintf('DM%d %s: %d -> %d px, fast window ~%.0f px (unpadded ~%.0f)%s\n', i, inf_name, ...
            n_src, n_pad, win_px, n_src*max(pad_info.ppact_c)/PPACT_D_NEW, ...
            ifelse(win_px > pad_info.nmin, ', ABOVE nMin: fast Jacobian cost will grow', ''));
    pad_all{i} = inf_padded;
end

%% 1c-pad. Write the padded influence-function files
% Needs the section above in the same session. Existing files are never overwritten.
for i = 1:numel(pad_paths)
    if isfile(pad_paths{i})
        error('build:infExists', '%s already exists; delete it to rebuild', pad_paths{i});
    end
end
for i = 1:numel(pad_paths)
    fitswrite(pad_all{i}, pad_paths{i});
    if ~isequal(fitsread(pad_paths{i}), pad_all{i})
        error('build:infWrite', 'Written %s does not match', pad_paths{i});
    end
    fprintf('Wrote %s\n', pad_paths{i});
end

%% 1d. Lyot stop amplitude and phase on the fine grid
% Why the Lyot moves too: get_inorm normalizes with the FPM out, through
% proptolyot_nofpm (singlelambda.py). With equal SPM and Lyot pdp it just
% multiplies the two masks. With unequal pdp it takes an FFT branch that keeps
% the field's sum instead of its values, so inorm comes out (4487/1366)^4 ~ 116x
% too large, and the Jacobian runs that branch once per actuator (~1.75 s each).
% With the Lyot at pdp 982 the pdps are equal and the shortcut is used again.
% Source: the compact Lyot, not PROPER's LS file. lyot_ph is not zero (it holds
% the compact model's aberrations; dropping it moves the DH field by ~3.5%),
% and the compact amplitude differs from PROPER's at the gray edges.
% Resampled as the complex field amp.*exp(1i*ph), like the epup. No 1/S
% rescale, unlike the epup: the Lyot is a transmission (values ~1), and a mask
% has to keep its values, not its total power.
% FPM-in propagation is unaffected: the FPM already band-limits the field, so
% the finer grid only changes how it's sampled (3e-6 change in the DH field in
% the in-memory Python test with this same complex Lyot).
% Self-contained: needs only the constants and local functions, not 1a-1c.

lyot_amp = fitsread(fullfile(src_band, 'any', 'lyot_amp.fits'));
lyot_ph  = fitsread(fullfile(src_band, 'any', 'subband0', 'lyot_ph.fits'));
l_coarse = lyot_amp .* exp(1i*lyot_ph);
l_open   = lyot_amp > 0.5;
fprintf('Lyot phase where open (amp > 0.5): rms %.3f rad, range %.3f to %.3f rad\n', ...
        std(lyot_ph(l_open)), min(lyot_ph(l_open)), max(lyot_ph(l_open)));

% The DFT interpolant is periodic over the 340 px array, so anything near the
% border would wrap to the opposite side. The Lyot must be zero there (up to
% rounding: the file holds ~1e-15 values).
b = [1:LYOT_BORDER, size(l_coarse, 1)-LYOT_BORDER+1:size(l_coarse, 1)];
border = max([abs(l_coarse(b, :)), abs(l_coarse(:, b)')], [], 'all')/max(abs(l_coarse(:)));
if border > 1e-12
    error('build:lyotBorder', 'Lyot is nonzero (%.2e of peak) within %d px of the array border', border, LYOT_BORDER);
end

l_fine = fourier_resample(l_coarse, S, LYOT_N);
lyot_amp_fine = abs(l_fine);
lyot_ph_fine  = angle(l_fine);
l_written = lyot_amp_fine .* exp(1i*lyot_ph_fine);   % what howfsc rebuilds from the files

% Same continuous function on a grid S times finer, so the sum of |L|^2 grows
% by S^2 (Parseval) if nothing was lost or added
lyot_power_err = sum(abs(l_written).^2, 'all')/S^2/sum(abs(l_coarse).^2, 'all') - 1;
fprintf('Lyot sum |L|^2 / S^2 vs coarse: %.2e\n', lyot_power_err);
fprintf('Lyot amplitude range: fine %.3f to %.3f, coarse %.3f to %.3f (excess is ringing at sharp edges)\n', ...
        min(lyot_amp_fine(:)), max(lyot_amp_fine(:)), min(lyot_amp(:)), max(lyot_amp(:)));

% Spectrum: same Fourier transform inside the coarse band, nothing beyond it
% (the same check as the epup's in 1b)
lf_nyq   = COMPACT_PDP/2;
lf_img   = -FT_CHECK_LAMD:0.25:FT_CHECK_LAMD;
lf_prof  = -480:1:480;
lf_in    = lf_prof(abs(lf_prof) <= floor(lf_nyq) - 4);
L_peak   = abs(mft_lamd(l_coarse, COMPACT_PDP, 0));
Lf_img   = mft_lamd(l_written, PROPER_PDP, lf_img);
Lc_img   = mft_lamd(l_coarse, COMPACT_PDP, lf_img);
lyot_ft_err = max(abs(Lf_img - Lc_img), [], 'all')/L_peak;
Lf_prof  = mft_lamd(l_written, PROPER_PDP, lf_prof);
Lc_cut   = mft_lamd(l_coarse, COMPACT_PDP, lf_in);
[lfu, lfv] = meshgrid(lf_prof);
lyot_ft_out = max(abs(Lf_prof(max(abs(lfu), abs(lfv)) > lf_nyq)))/L_peak;
fprintf('Lyot FT, |f| <= %g lam/D: max |L_fine - L_coarse| / peak = %.2e\n', FT_CHECK_LAMD, lyot_ft_err);
fprintf('Lyot FT beyond the coarse band: max |L_fine| / peak = %.2e\n', lyot_ft_out);

% Independent check of scale and center: PROPER's Lyot (what corgisim uses)
% against the new amplitude, for each 90 deg rotation. A wrong pdp or a 1 px
% shift raises the difference. The rotation is k = 3, unlike the SPM's k = 1;
% that's measured, not derived.
lyot_proper_raw = fitsread(proper_lyot_path);
diff_k = zeros(1, 4);
for k = 0:3
    p = insert_centerd(rot90(lyot_proper_raw, k), LYOT_N);
    diff_k(k+1) = mean(abs(lyot_amp_fine - p), 'all')/mean(p, 'all');
end
lyot_proper_diff = diff_k(LYOT_ROT_K + 1);
fprintf('Lyot amplitude vs PROPER LS, mean |diff| / mean, rot90 k = 0..3: %s\n', mat2str(diff_k, 3));
[~, k_best] = min(diff_k);

% Figure, same layout as the epup's in 1b. Amplitude is the file values: the
% compact lyot_amp has small negative values (to -0.02), which the fine |L|
% carries as a phase of pi, so those dips show as small positive bumps.
figure('Name', 'Lyot on the fine grid');
tl = tiledlayout(3, 4, 'TileSpacing', 'compact', 'Padding', 'loose');
title(tl, sprintf('Lyot: compact (%g px/D) upsampled to %g px/D', COMPACT_PDP, PROPER_PDP));
pupil_panels(lyot_amp, lyot_ph, lyot_amp_fine, lyot_ph_fine, 0.5, '');
cut_pair(lyot_amp, lyot_ph, COMPACT_PDP, lyot_amp_fine, lyot_ph_fine, PROPER_PDP, 0.5);
[Ic_nat, fc_nat] = native_focal(l_coarse, COMPACT_PDP);
[If_nat, ff_nat] = native_focal(l_written, PROPER_PDP);
focal_row(Ic_nat, fc_nat, If_nat, ff_nat, L_peak^2, [-14 0], 'compact', 'fine');
in_l = ismember(lf_prof, lf_in);
nexttile(11, [1 2]);
semilogy(lf_in, abs(Lc_cut(lf_in == 0, :)).^2/L_peak^2, ...
         lf_prof, abs(Lf_prof(lf_prof == 0, :)).^2/L_peak^2, '--', ...
         lf_in, abs(Lf_prof(lf_prof == 0, in_l) - Lc_cut(lf_in == 0, :)).^2/L_peak^2);
xline([-lf_nyq lf_nyq], ':', 'coarse Nyquist');
xlim([min(lf_prof) max(lf_prof)]);
xlabel('u (\lambda/D), v = 0');
ylabel('intensity / peak');
legend('coarse', 'fine', '|fine - coarse|^2', 'Location', 'southwest');
title('Spectrum, cut along u (MFT at the same points)');
grid on;

if abs(lyot_power_err) > MAX_LYOT_POWER_ERR || lyot_ft_err > MAX_FT_ERR || lyot_ft_out > MAX_LYOT_FT_OUT
    error('build:lyotResample', 'Lyot resample failed (power %.2e, FT %.2e, out of band %.2e)', ...
          lyot_power_err, lyot_ft_err, lyot_ft_out);
end
if k_best - 1 ~= LYOT_ROT_K || lyot_proper_diff > MAX_LYOT_PROPER_DIFF
    error('build:lyotProper', 'Lyot vs PROPER: best k = %d (expected %d), difference %.3f (> %.3f)', ...
          k_best - 1, LYOT_ROT_K, lyot_proper_diff, MAX_LYOT_PROPER_DIFF);
end

lyot_amp_path = fullfile(dst_band, 'any', 'lyot_amp_982.fits');
lyot_ph_path  = fullfile(dst_band, 'any', 'subband0', 'lyot_ph_982.fits');
if isfile(lyot_amp_path) || isfile(lyot_ph_path)
    error('build:lyotExists', '%s or %s already exists; delete it to rebuild', lyot_amp_path, lyot_ph_path);
end
fitswrite(lyot_amp_fine, lyot_amp_path);
fitswrite(lyot_ph_fine, lyot_ph_path);
if ~isequal(fitsread(lyot_amp_path), lyot_amp_fine) || ~isequal(fitsread(lyot_ph_path), lyot_ph_fine)
    error('build:lyotWrite', 'Written Lyot files do not match');
end
fprintf('Wrote %s and %s (%dx%d)\n', lyot_amp_path, lyot_ph_path, LYOT_N, LYOT_N);

%% 1e. howfsc_optical_model.yaml: point at the fine-grid files, rescale registration
% Edited as text, one line per key, because howfsc's yaml loader rejects
% custom keys. Always built from the source model's yaml, so rerunning this
% section rewrites the copy instead of scaling it twice.
% Unchanged on purpose: pitch and z (metres; howfsc derives px per metre from
% ppact_c*/pitch), thact, flipx, voltages, dminit, fs, fpm (focal plane, own
% ppl), dh, and tip/tilt. The Lyot gets its 1d files and pdp 982, like the SPM.

src_yaml = fullfile(src_band, src_dh, 'howfsc_optical_model.yaml');
dst_yaml = fullfile(dst_band, dst_dh, 'howfsc_optical_model.yaml');
lines = strsplit(fileread(src_yaml), newline);
[keys, vals] = yaml_keys(lines);

% Only subband 0 has fine-grid files
sub_keys = regexp(keys, '^sls\.([^.]+)\.', 'tokens', 'once');
sub_keys = unique(cellfun(@(t) t{1}, sub_keys(~cellfun(@isempty, sub_keys)), 'UniformOutput', false));
if ~isequal(sub_keys, {'0'})
    error('build:yamlSubbands', 'Expected subband 0 only in %s, found %s', src_yaml, strjoin(sub_keys, ', '));
end

% Same padding as 1c-pad (recomputed, so this section runs on its own)
inf_pad = jac_inf_pad(src_yaml, S, JAC_MAX_LAMD, PROPER_PDP, PPACT_D_NEW);

% {key pattern, new value from old value, expected number of matches}
fmt = @(x) sprintf('%.17g', x);
rules = {
    '^dms\.DM\d\.registration\.(dx|dy|ppact_cx|ppact_cy)$', @(v) fmt(str2double(v)*S), 8
    '^dms\.DM\d\.registration\.ppact_d$', @(v) fmt(PPACT_D_NEW), 2
    '^dms\.DM\d\.registration\.inffn$', @(v) regexprep(v, '\.fits$', sprintf('_ppact%d_pad%d.fits', PPACT_D_NEW, inf_pad)), 2
    '^sls\.0\.(sp|epup|lyot)\.(afn|pfn)$', @(v) regexprep(v, '\.fits$', '_982.fits'), 6
    '^sls\.0\.(sp|epup|lyot)\.pdp$', @(v) fmt(PROPER_PDP), 3
    };

new_lines = lines;
edited = false(size(lines));
for r = 1:size(rules, 1)
    hits = find(~cellfun(@isempty, regexp(keys, rules{r, 1}, 'once')));
    if numel(hits) ~= rules{r, 3}
        error('build:yamlKeys', 'Pattern %s matched %d keys, expected %d', rules{r, 1}, numel(hits), rules{r, 3});
    end
    for h = hits
        if edited(h)
            error('build:yamlKeys', 'Key %s matched more than one rule', keys{h});
        end
        if endsWith(keys{h}, 'ppact_d') && str2double(vals{h}) ~= PPACT_D_OLD
            error('build:yamlKeys', '%s is %s, expected %d', keys{h}, vals{h}, PPACT_D_OLD);
        end
        new_val = rules{r, 2}(vals{h});
        indent = regexp(lines{h}, '^\s*', 'match', 'once');
        leaf = regexp(keys{h}, '[^.]+$', 'match', 'once');
        new_lines{h} = sprintf('%s%s: %s', indent, leaf, new_val);
        edited(h) = true;
        fprintf('  %-34s %s -> %s\n', keys{h}, vals{h}, new_val);
    end
end

out_text = strjoin(new_lines, newline);
fid = fopen(dst_yaml, 'w');
fwrite(fid, out_text);
fclose(fid);

% Read back and check: same keys in the same order, only the edited lines
% differ, scaled values are exactly old*S, and every file it names exists
check_lines = strsplit(fileread(dst_yaml), newline);
[check_keys, check_vals] = yaml_keys(check_lines);
if ~isequal(check_keys, keys) || ~isequal(check_lines(~edited), lines(~edited))
    error('build:yamlWrite', 'Written yaml differs from the source outside the edited lines');
end
scaled = ~cellfun(@isempty, regexp(keys, rules{1, 1}, 'once'));
ratio_err = max(abs(str2double(check_vals(scaled))./str2double(vals(scaled)) - S));
if ratio_err > 1e-12
    error('build:yamlScale', 'Registration values scaled by S with error %.1e', ratio_err);
end
file_vals = check_vals(~cellfun(@isempty, regexp(check_vals, '\.(fits|yaml)$', 'once')));
missing = file_vals(~cellfun(@(v) isfile(fullfile(dst_band, dst_dh, v)), file_vals));
if ~isempty(missing)
    error('build:yamlFiles', 'Files named in %s do not exist: %s', dst_yaml, strjoin(missing, ', '));
end
fprintf('Wrote %s: %d lines edited, registration scaled by S (err %.1e), all %d files exist\n', ...
        dst_yaml, nnz(edited), ratio_err, numel(file_vals));

%% Local functions

function [keys, vals] = yaml_keys(lines)
% Full dotted key path (e.g. 'dms.DM1.registration.dx') and raw value string for
% each line of a simple block-style yaml; '' for lines that are not keys.
% Nesting is read from indentation, which is all howfsc_optical_model.yaml uses.
keys = repmat({''}, size(lines));
vals = repmat({''}, size(lines));
stack = {};
stack_indent = [];
for i = 1:numel(lines)
    tok = regexp(lines{i}, '^(\s*)([^\s#:][^:]*):\s*(.*?)\s*$', 'tokens', 'once');
    if isempty(tok)
        continue
    end
    indent = numel(tok{1});
    keep = stack_indent < indent;
    stack = [stack(keep), tok(2)];
    stack_indent = [stack_indent(keep), indent];
    keys{i} = strjoin(stack, '.');
    vals{i} = tok{3};
end
end

function [pad, info] = jac_inf_pad(yaml_path, s, max_lamd, pdp, ppact_d)
% Zero padding (design px per side) of the fine-grid influence functions so
% howfsc's fast-Jacobian window holds the off-axis walk plus diffraction spread
% up to max_lamd. Fine-grid values follow howfsc: pixpermeter = ppact_cx/pitch
% (dm.py), nMin = lam*max|dz|*pixpermeter^2 (get_fast_jac_precomp).
[keys, vals] = yaml_keys(strsplit(fileread(yaml_path), newline));
yval = @(pat) str2double(vals(~cellfun(@isempty, regexp(keys, pat, 'once'))));
lam   = yval('^sls\.\d+\.lam$');
z     = yval('^dms\.DM\d\.z$');
pitch = yval('^dms\.DM\d\.pitch$');
cx    = yval('^dms\.DM\d\.registration\.ppact_cx$')*s;
cy    = yval('^dms\.DM\d\.registration\.ppact_cy$')*s;
nact  = yval('^dms\.DM\d\.registration\.nact$');
if numel(z) ~= 2 || numel(pitch) ~= 2 || numel(cx) ~= 2 || numel(cy) ~= 2 || isempty(lam)
    error('build:padYaml', 'Expected 2 DMs and a lam in %s', yaml_path);
end
info.nmin    = max(lam)*abs(diff(z))*max(cx./pitch)^2;
info.walk    = max_lamd*info.nmin/pdp;
info.spread  = info.nmin/min([cx(:); cy(:)]);
info.ppact_c = [cx(:); cy(:)];
info.nact    = max(nact);
pad = ceil((info.walk + info.spread)*ppact_d/min([cx(:); cy(:)]));
end

function out = ifelse(cond, a, b)
if cond
    out = a;
else
    out = b;
end
end

function out = fourier_resample(in, s, n_out)
% Resample a square, centerd 2D array by s output px per input px onto an
% n_out x n_out grid, using exact trigonometric (DFT) interpolation. Both
% arrays are centerd at floor(N/2)+1 (howfsc's N//2). Exact for band-limited
% input; when downsampling (s < 1), frequencies above the output Nyquist are
% dropped instead of aliased.
n_in = size(in, 1);
x_out = ((1:n_out) - (floor(n_out/2) + 1))/s;   % output positions, in input px
if s < 1
    bandlimit = 0.5*s;   % output Nyquist, in cycles per input px
else
    bandlimit = [];
end
A = dft_interp_matrix(n_in, x_out, bandlimit);
out = A*in*A.';          % .' not ': a plain transpose, no complex conjugate
end

function A = dft_interp_matrix(n_in, x_out, bandlimit)
% Matrix that evaluates the DFT interpolant of a length-n_in sequence at
% positions x_out (input px, measured from the center sample floor(n_in/2)+1).
% For even n_in the Nyquist bin is split evenly between +/- n_in/2 so a real
% input stays real.
x_in = (0:n_in-1) - floor(n_in/2);
k = -floor(n_in/2):ceil(n_in/2)-1;
w = ones(size(k));
if mod(n_in, 2) == 0
    k(end+1) = n_in/2;
    w(end+1) = 0.5;
    w(1) = 0.5;
end
if ~isempty(bandlimit)
    keep = abs(k)/n_in <= bandlimit;
    k = k(keep);
    w = w(keep);
end
fwd = exp(-2i*pi*k(:)*x_in/n_in);                 % numel(k) x n_in
bwd = exp(2i*pi*x_out(:)*k/n_in) .* w/n_in;       % n_out x numel(k)
A = bwd*fwd;
end

function E = mft_lamd(e, pdp, f)
% Fourier transform of a centerd square pupil field e (pdp px per pupil
% diameter D) at focal-plane coordinates f (lam/D), on an f x f grid. Divided
% by pdp^2 (the pixel area in D^2), so fields sampled at different pdp agree.
x = ((1:size(e, 1)) - (floor(size(e, 1)/2) + 1))/pdp;   % pupil positions, in D
W = exp(-2i*pi*f(:)*x);
E = W*e*W.'/pdp^2;
end

function [I, f] = native_focal(e, pdp)
% |FFT|^2 of a centred square pupil array on its own natural focal grid: no
% padding, so spacing pdp/N lam/D and extent +/-pdp/2 lam/D (set by the array
% width and the pixel size). Divided by pdp^2 like mft_lamd, so arrays sampled
% at different pdp agree at the same lam/D.
n = size(e, 1);
I = abs(fftshift(fft2(ifftshift(e)))/pdp^2).^2;
f = ((1:n) - (floor(n/2) + 1))*pdp/n;
end

function [F, out] = box_power_outside(I, f, dF)
% Fraction of the total of I (on an f x f grid) outside the box
% |u|, |v| <= F, for F = dF, 2 dF, ... up to the grid edge
[fu, fv] = meshgrid(f);
bin = floor(max(abs(fu), abs(fv))/dF) + 1;
w   = accumarray(bin(:), I(:));
out = 1 - cumsum(w)/sum(w);
F   = (1:numel(w))'*dF;
end

function show_img(x, img, lims, ttl, unit)
% Image on centred pixel offsets x (both axes); NaN shows as blank
imagesc(x, x, img, 'AlphaData', ~isnan(img));
clim(lims);
axis image xy;
colorbar;
title(ttl);
xlabel(unit);
ylabel(unit);
end

function zoom_to(c_d, hw_d, pdp)
% Zoom the current axes to a square of half-width hw_d centred at c_d (x, y),
% both in pupil diameters, on a grid with pdp px per diameter
xlim((c_d(1) + [-1 1]*hw_d)*pdp);
ylim((c_d(2) + [-1 1]*hw_d)*pdp);
end

function pupil_panels(amp_c, ph_c, amp_f, ph_f, thr, note_f)
% Tiles 1-2 (amplitude) and 5-6 (phase) of a 3 x 4 layout: compact and fine,
% each in its own grid's pixels; amplitudes share one colour scale, phases
% another. Phase is shown only where the amplitude is above thr.
ph_c(amp_c < thr) = NaN;
ph_f(amp_f < thr) = NaN;
amp_lim = [0, max([amp_c(:); amp_f(:)])];
ph_lim  = [min([ph_c(:); ph_f(:)]), max([ph_c(:); ph_f(:)])];
xc = (1:size(amp_c, 1)) - (floor(size(amp_c, 1)/2) + 1);
xf = (1:size(amp_f, 1)) - (floor(size(amp_f, 1)/2) + 1);
nexttile(1);
show_img(xc, amp_c, amp_lim, 'Compact Amplitude', 'px');
nexttile(2);
show_img(xf, amp_f, amp_lim, ['Fine Amplitude', note_f], 'px');
nexttile(5);
show_img(xc, ph_c, ph_lim, 'Compact Phase [rad]', 'px');
nexttile(6);
show_img(xf, ph_f, ph_lim, 'Fine Phase [rad]', 'px');
end

function focal_row(I_c, f_c, I_f, f_f, peak2, lims, name_c, name_f)
% Tiles 9-10 of a 3 x 4 layout: each array's |FFT|^2 on its own natural grid
% (from native_focal), log10 / peak2, on the same lam/D axes so the different
% extents show. The dashed box is the coarse grid's extent.
b = max(f_c);
I = {I_c, I_f};
f = {f_c, f_f};
name = {name_c, name_f};
for i = 1:2
    nexttile(8 + i);
    imagesc(f{i}, f{i}, log10(I{i}/peak2), lims);
    axis image xy;
    xlim([min(f_f) max(f_f)]);
    ylim([min(f_f) max(f_f)]);
    colorbar;
    rectangle('Position', [-b -b 2*b 2*b], 'EdgeColor', 'w', 'LineStyle', '--');
    xlabel('\lambda/D');
    ylabel('\lambda/D');
    % title({sprintf('%s, FFT', name{i}), ...
           % sprintf('\\pm%.0f \\lambda/D, %.2f \\lambda/D per px', max(f{i}), f{i}(2) - f{i}(1))});
    title(sprintf('%s, FFT', name{i}));
end
end

function cut_pair(amp_c, ph_c, pdp_c, amp_f, ph_f, pdp_f, thr)
% Tiles 3-4 (amplitude) and 7-8 (phase) of a 3 x 4 layout: the center row,
% files written (lines) against files read (circles), on the one coordinate
% both grids share: position in pupil diameters, px / pdp. Phase only where
% the amplitude is above thr.
rc = floor(size(amp_c, 1)/2) + 1;
rf = floor(size(amp_f, 1)/2) + 1;
xc = ((1:size(amp_c, 1)) - rc)/pdp_c;
xf = ((1:size(amp_f, 1)) - rf)/pdp_f;
pc = ph_c(rc, :);
pc(amp_c(rc, :) < thr) = NaN;
pf = ph_f(rf, :);
pf(amp_f(rf, :) < thr) = NaN;
nexttile(3, [1 2]);
plot(xf, amp_f(rf, :), '-', xc, amp_c(rc, :), 'o');
xlabel('x/D, center row');
ylabel('amplitude');
legend('fine', 'compact', 'Location', 'south');
title('Center row, amplitude');
grid on;
nexttile(7, [1 2]);
plot(xf, pf, '-', xc, pc, 'o');
xlabel('x/D, center row');
ylabel('phase (rad)');
legend('fine', 'compact', 'Location', 'south');
title(sprintf('Center row, phase where amplitude > %.2g', thr));
grid on;
end

function out = insert_centerd(in, n_out)
% Zero-pad or crop a square array to n_out x n_out, keeping its center pixel
% (floor(N/2)+1) at the center. Same convention as howfsc's insertinto.
n_in = size(in, 1);
idx = (1:n_in) - (floor(n_in/2) + 1) + (floor(n_out/2) + 1);
keep = idx >= 1 & idx <= n_out;
out = zeros(n_out, class(in));
out(idx(keep), idx(keep)) = in(keep, keep);
end

function out = downsample_to_compact(in, n_out, ratio)
% Crude downsample of a centerd square array onto an n_out grid, ratio input
% px per output px. Only used for the orientation check: box-blur over about
% one output pixel to suppress the grating, then bilinear sampling.
n_in = size(in, 1);
w = max(1, round(ratio));
in = conv2(in, ones(w)/w^2, 'same');
c_in  = floor(n_in/2) + 1;
c_out = floor(n_out/2) + 1;
x = c_in + ((1:n_out) - c_out)*ratio;
[xx, yy] = meshgrid(x, x);
out = interp2(in, xx, yy, 'linear', 0);
end
