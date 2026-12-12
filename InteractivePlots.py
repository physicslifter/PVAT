"""
Interactive plots for performing analyses
"""
from VISAR import *
from matplotlib import pyplot as plt
from matplotlib.widgets import RangeSlider, Slider, Button, TextBox
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as pe
import pandas as pd
import numpy as np
from scipy import ndimage, signal
from scipy.fft import fft, ifft, fftfreq, fftshift
from scipy.signal import savgol_filter
from scipy.ndimage import map_coordinates
import shutil
import os
import json
import hashlib
import tempfile

plt.style.use(["fast"]) #fast plotting

#Helper functions
def launch_beamref_plot(fname, folder, sweep_speed, slit_size):
    from VISAR import RefImage
    from InteractivePlots import BeamAligner
    ref_img = RefImage(fname=fname, folder=folder, sweep_speed=sweep_speed, slit_size=slit_size)
    aligner = BeamAligner(ref_img)
    aligner.set_lineout_save_name(os.path.join(folder, "lineouts.csv"))
    aligner.set_correction_save_name(os.path.join(folder, "correction.csv"))
    aligner.show_plot()
    return aligner

def get_beamref_params(beamref_folder, real_data_csv=None):
    # The per-version metadata already identifies the original TIFF.
    for name in ("info.xlsx", "info.csv"):
        path = os.path.join(beamref_folder, name)
        if not os.path.isfile(path):
            continue
        table = pd.read_excel(path) if name.endswith(".xlsx") else pd.read_csv(path)
        if table.empty:
            continue
        table.columns = table.columns.str.strip().str.lower()
        row = table.iloc[0]
        fname = row.get("filepath", row.get("fpath", row.get("fname", "")))
        if not isinstance(fname, str) or not os.path.isfile(fname):
            continue
        sweep = row.get("sweep_speed", row.get("sweep_time"))
        slit = row.get("slit_size")
        if pd.isna(sweep) or pd.isna(slit):
            continue
        return fname, float(sweep), float(slit)
    raise ValueError("BeamRef metadata is missing its TIFF path or calibration parameters. "
                     "Create a new reference using the main GUI.")

def igor_like_phase(img, xmin, xmax, ymin, ymax, angle_deg, fmin, fmax, use_hann=True, vpf=1.0):
    angle = np.deg2rad(angle_deg)
    ny = ymax - ymin + 1
    nx = xmax - xmin + 1

    # Pre-allocate
    unit_phasor = np.zeros((nx, ny), dtype=np.complex128)

    # Column loop = IGOR's ii
    for ii, x0 in enumerate(range(xmin, xmax+1)):
        # Sample along a tilted line: x = x0 + p*tan(angle), y = ymin + p
        p = np.arange(ny)
        y_line = ymin + p
        x_line = x0 + np.tan(angle) * p

        # Bilinear sample the image along the line
        # map_coordinates expects (rows, cols) = (y, x)
        ctemp = map_coordinates(img, [y_line, x_line], order=1, mode='nearest').astype(np.float64)

        # DC removal (per column)
        ctemp = ctemp - ctemp.mean()

        # Optional window (Parzen/Hann)
        if use_hann:
            win = np.hanning(ny)
            ctemp_win = ctemp * win
        else:
            ctemp_win = ctemp

        # FFT (along y), hard band-pass
        spec = fft(ctemp_win)
        # frequency index in IGOR is integer bins; here treat fmin/fmax as bin indices or normalized freq
        # If fmin/fmax are normalized (0..0.5), map to bins:
        freqs = np.fft.fftfreq(ny)          # cycles/sample, symmetric
        band = (np.abs(freqs) >= fmin) & (np.abs(freqs) <= fmax)
        spec_filtered = np.where(band, spec, 0)

        # IFFT -> complex analytic-like signal (IGOR uses IFFT/C)
        analytic = ifft(spec_filtered)

        # Polar → phase for this column; unwrap along y
        phase_col = np.unwrap(np.angle(analytic))

        # Store unit phasor e^{i phi}
        unit_phasor[ii, :] = np.exp(1j * phase_col)

    # Cross-column phase increment and cumulative sum along x
    dphi = np.angle(unit_phasor[1:, :] / unit_phasor[:-1, :])      # Δϕ_x
    phi = np.zeros((nx, ny))
    phi[1:, :] = np.cumsum(dphi, axis=0)

    # Scale to physical units (match IGOR)
    phi *= (vpf / (2*np.pi))
    return phi.T   # return as [y, x] if you prefer

class ManualRefChop:
    """
    Plot for aligning a beam reference manually
    """
    def __init__(self, ref_img):
        self.ref = ref_img

class ManualBeamAlignment:
    """
    Interactive plot for aligning a beam
    """
    def __init__(self, ref_image:RefImage, beam_min, beam_max, num_chops:int):
        self.img = ref_image.img
        self.ref_image = ref_image
        self.beam_min = beam_min
        self.beam_max = beam_max
        self.num_chops = num_chops
        self.disp_img = self.img
        #self.disp_img.chop_by_space(beam_min, beam_max) #chop image to fit the beam bounds
        self.chop_spacing = (beam_max - beam_min)/num_chops
        self.beam_locs = self.beam_min + np.arange(0, num_chops)*self.chop_spacing + self.chop_spacing
        print(self.beam_locs)
        #self.beam_locs = np.array([int(i) for i in self.beam_locs])
        print(self.beam_locs)
        self.locs = {}
        for loc in self.beam_locs:
            self.locs[loc] = np.nan
        print(self.locs)

    def initialize_plot(self):
        #set up plot
        self.fig = plt.figure(figsize = (15, 6))
        self.visar_ax = self.fig.add_subplot(1, 2, 1)
        self.disp_img.show_data(self.visar_ax)
        self.lineout_ax = self.fig.add_subplot(1, 2, 2, sharex = self.visar_ax)
        self.fig.subplots_adjust(bottom = 0.3, left = 0.1)

        #set up sliders
        self.chop_slider_ax = self.fig.add_axes([0.15, 0.1, 0.25, 0.05])
        self.chop_slider = Slider(self.chop_slider_ax, "Chop Num", 0, self.num_chops - 1, valfmt='%0.0f', valstep = 1)
        self.center_slider_ax = self.fig.add_axes([0.6, 0.2, 0.3, 0.05])
        self.center_slider = Slider(ax = self.center_slider_ax, label = "Center", valmin = self.img.time.min(), valmax = self.img.time.max(), valinit = 0.5*(self.img.time.max() - self.img.time.min()))
        self.colormap_slider_ax = self.fig.add_axes([0.15, 0.15, 0.25, 0.05])
        self.colormap_slider = RangeSlider(self.colormap_slider_ax, "Heatmap Threshold", self.img.data.min(), self.img.data.max())
        self.time_bounds_slider_ax = self.fig.add_axes([0.15, 0.05, 0.25, 0.05])
        self.time_bounds_slider = RangeSlider(self.time_bounds_slider_ax, "time bounds", self.img.time.min(), self.img.time.max(), valinit = [self.img.time.min(), self.img.time.max()])

        #set up buttons
        self.mark_center_button_ax = self.fig.add_axes([0.7, 0.05, 0.1, 0.1])
        self.mark_center_button = Button(self.mark_center_button_ax, "Mark\n Center")
        self.save_button_ax = self.fig.add_axes([0.85, 0.05, 0.1, 0.1])
        self.save_button = Button(self.save_button_ax, "Save", color = "salmon")

        #set up tracker for the shots
        self.shot_tracker_ax = self.fig.add_axes([0.9, 0.3, 0.1, 0.6])
        self.shot_tracker_ax.hlines([np.arange(self.num_chops + 1)], xmin = 0, xmax = 1, zorder = 15)
        self.shot_tracker_ax.vlines([0, 1], ymin = 0, ymax = self.num_chops, zorder = 15)
        self.shot_tracker_ax.set_axis_off()
        self.tracker_fills = []
        for i in range(self.num_chops):
            self.shot_tracker_ax.text(0.5, i + 0.5, f"{i}", va = "center", ha = "center")
            self.tracker_fills.append(self.shot_tracker_ax.fill_between(x = [0, 1], y1 = [i, i], y2 = [i + 1, i + 1], color = "red", zorder = 0))
        #tracker should be a series of boxes of length num_chops
        #boxes are red for chops w/o the center marked
        #boxes are green for chops w/ center
        #if not all centers have been marked, nothing will happen when you hit save
        
        #show data

    def setup_visar_chops(self):
        self.bounding_vert_left = self.visar_ax.plot([self.img.time[0], self.img.time[0]], [self.img.space[0], self.img.space[-1]], color = "dodgerblue")
        self.bounding_vert_right = self.visar_ax.plot([self.img.time[-1], self.img.time[-1]], [self.img.space[0], self.img.space[-1]], color = "dodgerblue")
        self.visar_ax.hlines([np.arange(self.num_chops + 1)*((self.beam_max - self.beam_min)/self.num_chops) + self.beam_min], xmin = self.img.time[0], xmax = self.img.time[-1], color = "dodgerblue")
        self.chop_highlighter = self.visar_ax.fill_between([self.time_bounds_slider.val[0], self.time_bounds_slider.val[1]], y1 = [self.beam_min, self.beam_min], y2 = [self.beam_min + self.chop_spacing, self.beam_min + self.chop_spacing], color = "lime", alpha = 0.3)

    def setup_lineout(self):
        lineout = self.img.take_lineout(self.beam_min, self.beam_min + self.chop_spacing)
        self.lineout = self.lineout_ax.plot(self.img.time, lineout, label = "lineout")
        self.center_line = self.lineout_ax.plot([self.center_slider.val, self.center_slider.val], [lineout.min(), lineout.max()], color = "red", label = "center")
        self.visar_center = self.visar_ax.plot([self.center_slider.val, self.center_slider.val], [self.img.space.min(), self.img.space.max()], color = "lime")

    def update_colormap_slider(self, val):
        self.img.update_heatmap_threshold(vmin = val[0], vmax = val[1])
        self.fig.canvas.draw_idle()

    def update_time_bounds_slider(self, val):
        self.visar_ax.set_xlim(val[0], val[1])
        self.bounding_vert_left[0].set_xdata([val[0]])
        self.bounding_vert_right[0].set_xdata([val[1]])
        self.center_slider.valmin, self.center_slider.valmax = val
        self.center_slider_ax.set_xlim(val[0], val[1])
        if self.center_slider.val < val[0]:
            self.center_slider.set_val(val[0])
        if self.center_slider.val > val[1]:
            self.center_slider.set_val(val[1])
        self.fig.canvas.draw_idle()

    def update_center_slider(self, val):
        self.center_line[0].set_xdata([val, val])
        self.visar_center[0].set_xdata([val, val])
        self.fig.canvas.draw_idle()

    def update_chop_slider(self, val):
        #highlighting
        dummy = self.visar_ax.fill_between([self.time_bounds_slider.val[0], self.time_bounds_slider.val[1]], y1 = [self.beam_min + val*self.chop_spacing, self.beam_min + val*self.chop_spacing], y2 = [self.beam_min + (val + 1)*self.chop_spacing, self.beam_min + (val + 1)*self.chop_spacing], color = "lime", alpha = 0.3)
        dp = dummy.get_paths()[0]
        dummy.remove()
        self.chop_highlighter.set_paths([dp.vertices])
        #lineout
        lineout = self.img.take_lineout(self.beam_min + val*self.chop_spacing, self.beam_min + (val+1)*self.chop_spacing)
        print(self.beam_min + val*self.chop_spacing, self.beam_min + (val+1)*self.chop_spacing, self.img.space.min(), self.img.space.max())
        self.lineout[0].set_ydata(lineout)
        self.fig.canvas.draw_idle()
        self.lineout_ax.set_ylim(lineout.min(), lineout.max())

    def click_mark_center(self, val):
        #update the location for the center
        location = self.chop_slider.val*self.chop_spacing + self.chop_spacing + self.beam_min
        self.locs[location] = self.center_slider.val
        print(self.locs)
        #update the tracker
        #self.shot_tracker_ax.fill_between(x = [0, 1], y1 = [self.chop_slider.val, self.chop_slider.val], y2 = [self.chop_slider.val + 1, self.chop_slider.val + 1], zorder = 10)
        #self.shot_tracker_ax.text(0.5, self.chop_slider.val + 0.5, va = "center", ha = "center")
        self.tracker_fills[int(self.chop_slider.val)].set_facecolor("lime")
        self.fig.canvas.draw_idle()

    def click_save(self, val):
        test_pass = True
        for value in self.locs.values():
            if not np.isfinite(value):
                test_pass = False
        print(self.locs, test_pass)
        if not test_pass:
            calibration_message(self, "Mark every chop center before saving.")
            return
        if test_pass == True:
            correction = ImageCorrection()
            vals = [self.locs[beam_loc] for beam_loc in self.beam_locs]
            initial_val = vals[-1]
            vals = [initial_val - val for val in vals]
            print(self.beam_locs)
            self.beam_locs = [i for i in self.beam_locs]
            correction.create(space = self.beam_locs[::-1], time_shift = vals[::-1])
            print(self.beam_locs[::-1], vals[::-1])
            self.ref_image.correction = correction
            self.ref_image.has_correction = True
            self.ref_image.manual_correction_ready = True
            calibration_message(self, "Manual centers accepted. Return to BeamRef and Apply Correction.")

    def set_sliders(self):
        self.colormap_slider.on_changed(self.update_colormap_slider)
        self.time_bounds_slider.on_changed(self.update_time_bounds_slider)
        self.center_slider.on_changed(self.update_center_slider)
        self.chop_slider.on_changed(self.update_chop_slider)

    def set_buttons(self):
        self.mark_center_button.on_clicked(self.click_mark_center)
        self.save_button.on_clicked(self.click_save)

    def show_plot(self):
        self.initialize_plot()
        self.setup_visar_chops()
        self.setup_lineout()
        self.set_sliders()
        self.set_buttons()
        self.lineout_ax.legend()
        self.visar_ax.set_ylim(self.beam_min, self.beam_max)
        plt.show()


def _file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _reference_signature(beam, shot_ref=None):
    paths = [os.path.join(beam, name) for name in ("correction.csv", "lineouts.csv")]
    if shot_ref:
        paths.extend(os.path.join(shot_ref, name) for name in ("info.csv", "time.csv"))
    return [_file_digest(path) for path in paths]


def _check_saved_references(folder, beam, shot_ref=None):
    info = pd.read_csv(os.path.join(folder, "info.csv")).iloc[0]
    stored = info.get("reference_signature", "")
    if isinstance(stored, str) and stored:
        if json.loads(stored) != _reference_signature(beam, shot_ref):
            raise ValueError("Reference calibration changed. Reapply corrections and save calibration.")
    if shot_ref:
        _check_saved_references(shot_ref, beam)


def _restore_calibrated_image(aligner, kind):
    """Reconstruct from the raw image and saved calibration, never apply twice."""
    import copy
    folder = aligner.ref.folder if kind == "beam" else aligner.folder
    time_file = "lineouts.csv" if kind == "beam" else "time.csv"
    if not os.path.isfile(os.path.join(folder, time_file)):
        return
    img = aligner.ref.img if kind == "beam" else aligner.img
    try:
        candidate = copy.deepcopy(img)
        beam = folder if kind == "beam" else aligner.beam_ref
        shot_ref = aligner.shot_ref if kind == "shot" else None
        if kind != "beam":
            _check_saved_references(folder, beam, shot_ref)
        correction = ImageCorrection(os.path.join(beam, "correction.csv"))
        candidate.apply_correction(correction)
        angle = 0.0
        if kind == "shotref":
            info = pd.read_csv(os.path.join(folder, "info.csv")).iloc[0]
            angle = float(info["shear"])
            steps = info.get("shear_steps", "")
            angles = json.loads(steps) if isinstance(steps, str) and steps else [angle]
            for step in angles:
                candidate.shear_data(float(step))
        elif kind == "shot":
            angle = float(pd.read_csv(os.path.join(shot_ref, "info.csv")).iloc[0]["shear"])
            candidate.shear_data(angle)
        time = pd.read_csv(os.path.join(folder, time_file))["time"].to_numpy(dtype=float)
        if len(time) != candidate.data.shape[1] or not np.all(np.isfinite(time)) or not np.all(np.diff(time)>0):
            raise ValueError("Saved time axis does not match reconstructed image.")
        candidate.align_time(time)
        if kind == "beam":
            aligner.ref.img = candidate
            aligner.ref.correction = correction
            aligner.ref.has_correction = aligner.has_correction = aligner.correction_applied = True
        else:
            aligner.img = candidate
            aligner.beam_calibration_applied = True
            aligner._applied_beam_signature = _file_digest(os.path.join(beam, "correction.csv"))
            if kind == "shot":
                aligner.shot_shear_applied = True
                aligner._applied_shotref_signature = _file_digest(os.path.join(shot_ref, "info.csv"))
            else:
                aligner.sheared_angle = angle
                aligner._shear_steps = list(angles)
        aligner._restored_calibration = True
    except Exception as exc:
        aligner._restore_warning = f"Cannot restore calibration: {exc}"
        print(aligner._restore_warning)


def _saved_reference_signature(aligner, shot=False):
    if getattr(aligner, "_applied_beam_signature", None) != _file_digest(os.path.join(aligner.beam_ref, "correction.csv")):
        raise ValueError("Beam correction changed since it was applied. Reopen and recalibrate.")
    if shot:
        if getattr(aligner, "_applied_shotref_signature", None) != _file_digest(os.path.join(aligner.shot_ref, "info.csv")):
            raise ValueError("ShotRef changed since shear was applied. Reopen and recalibrate.")
        _check_saved_references(aligner.shot_ref, aligner.beam_ref)
    return json.dumps(_reference_signature(aligner.beam_ref, aligner.shot_ref if shot else None))


class BeamAligner:
    """
    Interactive plot for aligning the beam
    """
    def __init__(self, ref_img:RefImage):
        self.ref = ref_img
        self.name = os.path.splitext(os.path.basename(ref_img.fname))[0]
        self.showing_visar = False
        self.showing_lineouts = False
        self.has_lineout_bounds = False
        self.has_chop = False
        self.correction_save_name = None
        self.timing_save_name = None
        self.manual_chop = False
        self.has_manual_correction = False
        self.has_correction = False
        #self.ref.img.data = ndimage.uniform_filter(self.ref.img.data, size = (int(len(self.ref.img.space)/50), int(len(self.ref.img.time)/50)))
        #self.ref.img.data = ndimage.minimum_filter(self.ref.img.data, size = (int(len(self.ref.img.space)/50), int(len(self.ref.img.time)/50)))
        #self.ref.img.data[self.ref.img.data < np.median(self.ref.img.data)/2] = 0.01

    def initialize_plot(self):
        """
        Set up the plot
        """
        self.fig = plt.figure(figsize = (10,8))
        gs = GridSpec(1, 3, figure = self.fig)
        self.img_ax = self.fig.add_subplot(gs[0, :2])
        self.img_ax.set_title(self.name)
        self.lineout_ax = self.fig.add_subplot(gs[0, 2], sharex = self.img_ax)
        self.lineout_ax.set_title("Lineouts")
        #Create space for sliders
        self.fig.subplots_adjust(bottom=0.3)
        #slider axes
        self.lineout_slider_ax = self.fig.add_axes([0.2, 0.16, 0.33, 0.03])
        self.colormap_slider_ax = self.fig.add_axes([0.2, 0.12, 0.33, 0.03])
        self.chopper_slider_ax = self.fig.add_axes([0.2, 0.08, 0.33, 0.03])
        self.fiducual_lineout_slider_ax = self.fig.add_axes([0.2, 0.2, 0.33, 0.03])
        self.time_shift_slider_ax = self.fig.add_axes([0.2, 0.04, 0.33, 0.03])

        #Getting initial slider bounds
        beam_slider_min = self.ref.img.space.min() + (self.ref.img.space.max() - self.ref.img.space.min())*0.1
        beam_slider_max = self.ref.img.space.min() + (self.ref.img.space.max() - self.ref.img.space.min())*0.5
        fiducial_slider_max = int(self.ref.img.space.max() - 70*self.ref.img.space_per_pixel)
        fiducial_slider_min = fiducial_slider_max - 40*self.ref.img.space_per_pixel

        #add sliders to the plot
        self.beam_lineout_slider = RangeSlider(self.lineout_slider_ax, "Beam Lineout", self.ref.img.space.min(), self.ref.img.space.max(), valinit = [beam_slider_min, beam_slider_max])
        self.colormap_slider = RangeSlider(self.colormap_slider_ax, "Heatmap Threshold", self.ref.img.data.min(), self.ref.img.data.max())
        self.chopper_slider = Slider(self.chopper_slider_ax, "Num Chops", 2, 100, valinit = 10, valstep = 1)
        self.fiducial_lineout_slider = RangeSlider(self.fiducual_lineout_slider_ax, "Fiducial\nLineout", self.ref.img.space.min(), self.ref.img.space.max(), valinit = [fiducial_slider_min, fiducial_slider_max])
        self.time_shift_slider = Slider(self.time_shift_slider_ax, "Start Time", self.ref.img.time.min(), self.ref.img.time.max(), valinit = 0)

        #Adding buttons for performing functions
        self.get_chop_ax = self.fig.add_axes([0.67, 0.205, 0.14, 0.055])
        self.apply_correction_ax = self.fig.add_axes([0.67, 0.14, 0.14, 0.055])
        self.take_lineout_ax = self.fig.add_axes([0.67, 0.075, 0.14, 0.055])
        self.save_time_calibration_ax = self.fig.add_axes([0.83, 0.075, 0.14, 0.055])
        self.center_time_ax = self.fig.add_axes([0.83, 0.14, 0.14, 0.055])
        self.manual_chop_ax = self.fig.add_axes([0.83, 0.205, 0.14, 0.055])

        self.get_chop_button = Button(self.get_chop_ax, "Auto Chop")
        self.apply_correction_button = Button(self.apply_correction_ax, "Apply\nCorrection")
        self.take_lineout_button = Button(self.take_lineout_ax, "Take\nLineout")
        self.save_time_calibration_button = Button(self.save_time_calibration_ax, "Save Time\nCalibration")
        self.center_time_button = Button(self.center_time_ax, "Center Time")
        self.manual_chop_button = Button(self.manual_chop_ax, "Manual Chop")
        
        #Saving progress
        self.save_progress_ax = self.fig.add_axes([0.67, 0.01, 0.30, 0.05])
        self.save_progress_button = Button(self.save_progress_ax, "Save & Exit")
        self.save_progress_button.on_clicked(lambda event: self.save_and_exit())

    def plot_visar(self):
        self.ref.img.show_data(ax = self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        self.showing_visar = True

    def plot_lineouts(self):
        fiducial_lineout = self.ref.img.take_lineout(min = self.fiducial_lineout_slider.val[0], max = self.fiducial_lineout_slider.val[1])
        beam_lineout = self.ref.img.take_lineout(min = self.beam_lineout_slider.val[0], max = self.beam_lineout_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        beam_lineout = beam_lineout - np.median(beam_lineout)
        self.fiducial_lineout = self.lineout_ax.plot(self.ref.img.time, fiducial_lineout/fiducial_lineout.max(), label = "Fiducial", c = "green")[0]
        self.beam_lineout = self.lineout_ax.plot(self.ref.img.time, beam_lineout/beam_lineout.max(), label = "Beam", c = "goldenrod")[0]
        half_loc = self.get_half_max(self.ref.img.time, beam_lineout)
        self.lineout_half_label = self.lineout_ax.axhline(half_loc, xmin = self.ref.img.time.min(), xmax = self.ref.img.time.max(), label = "Drive Half Max", c = "red")
        beam_lineout = beam_lineout/beam_lineout.max()
        self.lineout_ax.legend()
        self.current_beam_lineout = beam_lineout
        self.current_fiducial_lineout = fiducial_lineout
        self.showing_lineouts = True

    def plot_lineout_bounds(self):
        self.fiducial_max = self.img_ax.axhline(self.fiducial_lineout_slider.val[1], xmin = self.ref.img.time.min(), xmax = self.ref.img.time.max(), c = "lime", label = "Fiducial Lineout")
        self.fiducial_min = self.img_ax.axhline(self.fiducial_lineout_slider.val[0], xmin = self.ref.img.time.min(), xmax = self.ref.img.time.max(), c = "lime", label = "Beam Lineout")
        self.beam_max = self.img_ax.axhline(self.beam_lineout_slider.val[1], xmin = self.ref.img.time.min(), xmax = self.ref.img.time.max(), c = "yellow")
        self.beam_min = self.img_ax.axhline(self.beam_lineout_slider.val[0], xmin = self.ref.img.time.min(), xmax = self.ref.img.time.max(), c = "yellow")
        self.zero_time_img = self.img_ax.axvline(self.time_shift_slider.val, ymin = self.ref.img.space.min(), ymax = self.ref.img.space.max())
        self.zero_time_lineout = self.lineout_ax.axvline(self.time_shift_slider.val, ymin = 0, ymax = 1)
        self.has_lineout_bounds = True

    def update_beam_slider(self, val):
        self.beam_min.set_ydata([val[0], val[0]])
        self.beam_max.set_ydata([val[1], val[1]])

    def update_fiducial_slider(self, val):
        self.fiducial_min.set_ydata([val[0], val[0]])
        self.fiducial_max.set_ydata([val[1], val[1]])

    def update_colormap_slider(self, val):
        self.ref.img.update_heatmap_threshold(vmin = val[0], vmax = val[1])
        self.fig.canvas.draw_idle()

    def update_time_slider(self, val): 
        self.zero_time_img.set_xdata([val, val])
        self.zero_time_lineout.set_xdata([val, val])
        self.fig.canvas.draw_idle()

    def get_half_max(self, time, lineout):
        #gets the half max of a beam profile
        lineout = lineout
        try:
            peak = GaussianPeak(x = time, y = np.nan_to_num(lineout, nan = 0))
        except (RuntimeError, ValueError):
            calibration_message(self, "Beam peak fit unavailable; inspect bounds or use Manual Chop.")
            return 0.5
        print(peak.background/lineout.max(), peak.amp/lineout.max(), peak.mean/lineout.max(), peak.std_dev/lineout.max())
        scaled_background = peak.background/lineout.max()
        loc = scaled_background + 0.5*(1 - scaled_background)
        return loc

    def take_lineouts(self):
        fiducial_lineout = self.ref.img.take_lineout(min = self.fiducial_lineout_slider.val[0], max = self.fiducial_lineout_slider.val[1])
        beam_lineout = self.ref.img.take_lineout(min = self.beam_lineout_slider.val[0], max = self.beam_lineout_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        beam_lineout = beam_lineout - np.median(beam_lineout)
        self.fiducial_lineout.set_xdata(self.ref.img.time)
        self.fiducial_lineout.set_ydata(fiducial_lineout/fiducial_lineout.max())
        self.beam_lineout.set_xdata(self.ref.img.time)
        self.beam_lineout.set_ydata(beam_lineout/beam_lineout.max())
        beam_lineout = beam_lineout/beam_lineout.max()
        no_zeros = beam_lineout[beam_lineout != 0]
        half_loc = self.get_half_max(self.ref.img.time, beam_lineout)
        half_loc = self.get_half_max(self.ref.img.time, beam_lineout)
        self.lineout_half_label.set_xdata([self.ref.img.time.min(), self.ref.img.time.max()])
        self.lineout_half_label.set_ydata([half_loc, half_loc])
        print("Lineout Taken")
        chop = [int(0.1*len(self.ref.img.time)), int(0.9*len(self.ref.img.time))]
        ymin = min((beam_lineout[chop[0]:chop[1]]/beam_lineout.max()).min(), (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min())
        ymax = max((beam_lineout/beam_lineout[chop[0]:chop[1]].max()).max(), (fiducial_lineout/fiducial_lineout[chop[0]:chop[1]].max()).max())
        self.lineout_ax.set_ylim(ymin, ymax)
        self.current_beam_lineout = beam_lineout
        print(1)
        self.current_fiducial_lineout = fiducial_lineout
        print(1)
        self.fig.canvas.draw_idle()
        print("DONE")

    def click_take_lineout(self, val):
        self.take_lineouts()

    def click_get_chop(self, val):
        if getattr(self, "correction_applied", False):
            calibration_message(self, "Correction already applied. Open a new version to recalibrate.")
            return
        self.manual_chop = False
        self.has_correction = False
        self._chop_failed = False
        try:
            self.ref.chop_beam(ybounds=self.beam_lineout_slider.val, num_slices=int(self.chopper_slider.val))
            self.ref.plot_chop(minmax=self.colormap_slider.val)
            self.has_correction = True
            calibration_message(self, "Auto Chop complete. Inspect the fits, then Apply Correction.")
        except (RuntimeError, ValueError) as exc:
            self._chop_failed = True
            calibration_message(self, f"Auto Chop failed: {exc}. Adjust beam bounds/chops or use Manual Chop.")

    def click_zero_time(self, val):
        self.take_lineouts()
        self.ref.img.set_time_to_zero(self.time_shift_slider.val)
        self.ref.img.show_data(self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        self.time_shift_slider.valmin = self.ref.img.time.min()
        self.time_shift_slider.valmax = self.ref.img.time.max()
        self.time_shift_slider_ax.set_xlim(self.ref.img.time.min(), self.ref.img.time.max())
        self.time_shift_slider.set_val(0)
        self.fiducial_lineout.set_xdata(self.ref.img.time)
        self.beam_lineout.set_xdata(self.ref.img.time)
        self.lineout_half_label.set_xdata([self.ref.img.time.min(), self.ref.img.time.max()])
        self.img_ax.set_xlim(self.ref.img.time.min(), self.ref.img.time.max())
        self.fig.canvas.draw_idle()

    def set_correction_save_name(self, fname):
        self.correction_save_name = fname

    def set_lineout_save_name(self, fname):
        self.timing_save_name = fname

    def click_apply_correction(self, val):
        if getattr(self, "correction_applied", False):
            calibration_message(self, "Beam correction already applied to this image.")
            return
        try:
            path = os.path.join(self.ref.folder, "correction.csv")
            if self.manual_chop:
                if not getattr(self.ref, "manual_correction_ready", False):
                    raise ValueError("Complete and save every Manual Chop center first.")
                correction = self.ref.correction
            elif self.ref.beam_chopped and not getattr(self, "_chop_failed", False):
                correction = ImageCorrection()
                correction.create(space=self.ref.locs, time_shift=-np.asarray(self.ref.time_shifts))
            elif not getattr(self, "_chop_failed", False) and os.path.isfile(path):
                correction = ImageCorrection(path)
            else:
                raise ValueError("Complete a successful Auto Chop or Manual Chop first.")
            if not np.all(np.isfinite(correction.time_shift)):
                raise ValueError("Correction contains invalid time shifts.")
            self.ref.img.apply_correction(correction)
            # Existing lineouts from an incomplete draft predate this correction.
            # Keep a backup, but do not let them mark the new calibration complete.
            lineouts_path = os.path.join(self.ref.folder, "lineouts.csv")
            if os.path.isfile(lineouts_path):
                os.replace(lineouts_path, os.path.join(self.ref.folder, "lineouts.before_correction.csv"))
            correction.save(path)
            self.ref.correction = correction
            self.ref.has_correction = self.has_correction = self.correction_applied = True
            self.ref.img.show_data(self.img_ax, minmax=self.colormap_slider.val)
            self.time_shift_slider.valmin = self.ref.img.time.min()
            self.time_shift_slider.valmax = self.ref.img.time.max()
            calibration_message(self, "Correction applied and saved. Center Time, Take Lineout, then Save Time Calibration.")
        except (RuntimeError, ValueError, OSError) as exc:
            calibration_message(self, f"Beam correction not applied: {exc}")

    def click_manual_chop(self, val):
        if getattr(self, "correction_applied", False):
            calibration_message(self, "Correction already applied. Open a new version to recalibrate.")
            return
        count = int(self.chopper_slider.val)
        lo, hi = self.beam_lineout_slider.val
        if count < 2 or hi <= lo:
            calibration_message(self, "Select a beam region and at least two chops.")
            return
        self.manual_chop = True
        self.ref.manual_correction_ready = False
        self.manual_aligner = ManualBeamAlignment(self.ref, lo, hi, count)
        self.manual_aligner.show_plot()

    def get_lineout_save_name(self):
        self.timing_save_name = f"{self.ref.folder}/lineouts.csv"

    def click_save_time_cal(self, val):
        if not getattr(self, "correction_applied", False):
            calibration_message(self, "Apply a successful beam correction before saving lineouts.")
            return
        self.take_lineouts()
        self.get_lineout_save_name()
        print(self.timing_save_name)
        if self.timing_save_name != None:
            fiducial_lineout = self.fiducial_lineout.get_ydata()
            beam_lineout = self.beam_lineout.get_ydata()
            time = self.fiducial_lineout.get_xdata()
            if len(time) != len(self.ref.img.time) or not np.allclose(time, self.ref.img.time):
                calibration_message(self, "Take Lineout after applying correction and centering time.")
                return
            if not all(np.all(np.isfinite(a)) for a in (time, beam_lineout, fiducial_lineout)):
                calibration_message(self, "Invalid lineouts. Check beam and fiducial bounds.")
                return
            df = pd.DataFrame({"time": time, "beam": beam_lineout, "fiducial": fiducial_lineout})
            df.to_csv(self.timing_save_name)
            self.save_progress()
        else:
            pass

    def set_sliders(self):
        """
        Setting functions to sliders
        """
        self.fiducial_lineout_slider.on_changed(self.update_fiducial_slider)
        self.beam_lineout_slider.on_changed(self.update_beam_slider)
        self.colormap_slider.on_changed(self.update_colormap_slider)
        self.time_shift_slider.on_changed(self.update_time_slider)

    def set_buttons(self):
        self.take_lineout_button.on_clicked(self.click_take_lineout)
        self.get_chop_button.on_clicked(self.click_get_chop)
        self.apply_correction_button.on_clicked(self.click_apply_correction)
        self.center_time_button.on_clicked(self.click_zero_time)
        self.save_time_calibration_button.on_clicked(self.click_save_time_cal)
        self.manual_chop_button.on_clicked(self.click_manual_chop)

    def get_state_dict(self):
        return {
            "beam_lineout_slider_min": self.beam_lineout_slider.val[0],
            "beam_lineout_slider_max": self.beam_lineout_slider.val[1],
            "colormap_slider_min": self.colormap_slider.val[0],
            "colormap_slider_max": self.colormap_slider.val[1],
            "chopper_slider": self.chopper_slider.val,
            "fiducial_lineout_slider_min": self.fiducial_lineout_slider.val[0],
            "fiducial_lineout_slider_max": self.fiducial_lineout_slider.val[1],
            "time_shift_slider": self.time_shift_slider.val,
        }

    def set_state_from_dict(self, state):
        try:
            self.beam_lineout_slider.set_val([float(state["beam_lineout_slider_min"]), float(state["beam_lineout_slider_max"])])
            self.colormap_slider.set_val([float(state["colormap_slider_min"]), float(state["colormap_slider_max"])])
            self.chopper_slider.set_val(float(state["chopper_slider"]))
            self.fiducial_lineout_slider.set_val([float(state["fiducial_lineout_slider_min"]), float(state["fiducial_lineout_slider_max"])])
            self.time_shift_slider.set_val(float(state["time_shift_slider"]))
            # Add more as needed
        except Exception as e:
            print(f"Error loading progress: {e}")
    
    def save_progress(self):
        state = self.get_state_dict()
        df = pd.DataFrame([state])
        progress_path = os.path.join(self.ref.folder, "progress.csv")
        df.to_csv(progress_path, index=False)

    def save_and_exit(self):
        self.save_progress()
        callback = getattr(self, "return_to_group", None)
        if callback:
            callback()
        else:
            plt.close(self.fig)

    def load_progress(self):
        progress_path = os.path.join(self.ref.folder, "progress.csv")
        if os.path.exists(progress_path):
            df = pd.read_csv(progress_path)
            if not df.empty:
                self.set_state_from_dict(df.iloc[0].to_dict())

    def save_info(self):
        """
        Saves the information for the alignment
        """
        print(self.ref.fname, self.ref.sweep_speed, self.ref.slit_size)
        #slit_size = "None" if type(self.ref.slit_size) == type(None) else self.ref.slit_size
        slit_size = self.ref.slit_size
        info = pd.DataFrame({"fpath": [self.ref.fname], "sweep_speed": [self.ref.sweep_speed], "slit_size": [slit_size]})
        info.to_csv(f"{self.ref.folder}/info.csv")

    def show_plot(self):
        _restore_calibrated_image(self, "beam")
        self.initialize_plot()
        if self.showing_visar == False:
            self.plot_visar()
        if self.showing_lineouts == False:
            self.plot_lineouts()
        if self.has_lineout_bounds == False:
            self.plot_lineout_bounds()
        self.set_sliders()
        self.set_buttons()
        self.load_progress()
        if getattr(self, "_restored_calibration", False):
            saved = pd.read_csv(os.path.join(self.ref.folder, "lineouts.csv"))
            self.fiducial_lineout.set_data(saved.time, saved.fiducial)
            self.beam_lineout.set_data(saved.time, saved.beam)
        if getattr(self, "_restore_warning", ""):
            calibration_message(self, self._restore_warning)
        self.save_info()
        plt.show()


def calibration_message(aligner, message):
    """Show actionable calibration feedback in the plot and the terminal."""
    print(message)
    if not hasattr(aligner, 'fig'):
        return
    if not hasattr(aligner, '_calibration_message'):
        aligner._calibration_message = aligner.fig.text(
            .5, .98, '', ha='center', va='top', fontsize=10, wrap=True)
    aligner._calibration_message.set_text(message)
    aligner.fig.canvas.draw_idle()


class ShotRefAligner:
    """
    Class for aligning a shot ref
    """
    def __init__(self, img:VISARImage):
        self.img = img
        self.name = os.path.splitext(os.path.basename(img.fname))[0]
        self.showing_visar = False
        self.showing_lineout = False
        self.beam_ref = ""
        self.folder = ""
        self.has_shear_line = False
        self.sheared_angle = 0
        self.has_ref_lineout = 0
        self.beam_calibration_applied = False

    def initialize_plot(self):
        self.fig = plt.figure(figsize = (10, 8))
        gs = GridSpec(3, 1, figure = self.fig)

        #create axes
        self.img_ax = self.fig.add_subplot(gs[:2, 0])
        self.img_ax.set_title(f"Time & Space Calibration: {self.name}")
        self.lineout_ax = self.fig.add_subplot(gs[2,0])
        plt.setp(self.img_ax.get_xticklabels(), visible=False)

        #Label timing sections
        self.fig.text(0.75, 0.59, "Shearing", size = "large", weight = "bold")
        self.fig.text(0.75, 0.27, "Timing", size = "large", weight = "bold")
        self.fig.text(0.75, 0.87, "Beam\nReference", size = "large", weight = "bold")

        #create room for buttons
        self.fig.subplots_adjust(right = 0.7, bottom = 0.2)

        #create shearing button axes
        self.add_shear_button_ax = self.fig.add_axes([0.72, 0.5, 0.14, 0.07])
        self.shear_button_ax = self.fig.add_axes([0.72, 0.4, 0.14, 0.07])

        #create shearing buttons
        self.add_shear_button = Button(self.add_shear_button_ax, label = "Add Shear")
        self.shear_button = Button(self.shear_button_ax, label = "Shear")

        #create shear slider
        self.shear_slider_ax = self.fig.add_axes([0.9, 0.3, 0.03, 0.25])
        self.shear_slider = Slider(ax = self.shear_slider_ax, label = "Shear\nAngle", valmin = -3, valmax = 3, valinit = 0, orientation = "vertical")

        #bottom sliders
        self.colormap_slider_ax = self.fig.add_axes([0.15, 0.1, 0.45, 0.03])
        self.time_shift_slider_ax = self.fig.add_axes([0.15, 0.06, 0.45, 0.03])
        self.fiducial_slider_ax = self.fig.add_axes([0.15, 0.02, 0.45, 0.03])
        self.colormap_slider = RangeSlider(self.colormap_slider_ax, "Heatmap\nThreshold", self.img.data.min(), self.img.data.max())
        self.time_shift_slider = Slider(self.time_shift_slider_ax, "Time Shift", -self.img.sweep_speed/2, self.img.sweep_speed/2, valinit = 0)
        self.fiducial_slider = RangeSlider(self.fiducial_slider_ax, "Fiducial Bounds", valmin = self.img.space.min(), valmax = self.img.space.max())

        #timing buttons
        self.save_time_calibration_ax = self.fig.add_axes([0.72, 0.10, 0.19, 0.065])
        self.center_time_ax = self.fig.add_axes([0.72, 0.18, 0.19, 0.065])
        self.save_time_calibration_button = Button(self.save_time_calibration_ax, "Save Time\nCalibration")
        self.center_time_button = Button(self.center_time_ax, "Center Time")

        #Beam Calibration Buttons
        self.beam_calibration_button_ax = self.fig.add_axes([0.72, 0.73, 0.14, 0.07])
        self.beam_calibration_lineout_button_ax = self.fig.add_axes([0.72, 0.64, 0.14, 0.07])
        self.beam_calibration_button = Button(self.beam_calibration_button_ax, "Apply Beam\nCalibration")
        self.beam_calibration_lineout_button = Button(self.beam_calibration_lineout_button_ax, "Get Ref\nLineout")
        
        
        #Save Progress
        self.save_progress_ax = self.fig.add_axes([0.72, 0.025, 0.19, 0.055])
        self.save_progress_button = Button(self.save_progress_ax, "Save & Exit")
        self.save_progress_button.on_clicked(lambda event: self.save_and_exit())

    def plot_initial_lineouts(self):
        """
        Plots lineouts and fiducial bounds
        """
        self.fiducial_lower = self.img_ax.axhline([self.fiducial_slider.val[0]], xmin = self.img.time.min(), xmax = self.img.time.max(), color = "lime", label = "Fiducial Bounds")
        self.fiducial_upper = self.img_ax.axhline([self.fiducial_slider.val[1]], xmin = self.img.time.min(), xmax = self.img.time.max(), color = "lime")
        fiducial_lineout = self.img.take_lineout(min = self.fiducial_slider.val[0], max = self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        self.fiducial_lineout = self.lineout_ax.plot(self.img.time, fiducial_lineout/fiducial_lineout.max(), label = "Fiducial")[0]
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)
        self.showing_lineout = True

    def update_fiducial_bounds(self, val):
        vmin, vmax = val
        self.fiducial_lower.set_ydata([vmin, vmin])
        self.fiducial_upper.set_ydata([vmax, vmax])
        fiducial_lineout = self.img.take_lineout(vmin, vmax)
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        self.fiducial_lineout.set_xdata(self.img.time)
        self.fiducial_lineout.set_ydata(fiducial_lineout/fiducial_lineout.max())
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)

    def set_beam_ref_folder(self, folder):
        self.beam_ref = folder
        
    def set_shot_ref_folder(self, folder):
        self.shot_ref = folder

    def set_folder(self, folder):
        self.folder = folder

    def plot_visar(self):
        self.img.show_data(ax = self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        self.showing_visar = True

    def update_colormap_slider(self, val):
        self.img.update_heatmap_threshold(vmin = val[0], vmax = val[1])
        self.fig.canvas.draw_idle()

    def update_time_shift_slider(self, val):
        fiducial_lineout = self.img.take_lineout(self.fiducial_slider.val[0], self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)
        self.fiducial_lineout.set_xdata(self.img.time - val)
        self.fiducial_lineout.set_ydata(fiducial_lineout/fiducial_lineout.max())
        self.fig.canvas.draw_idle()

    def click_get_ref_lineout(self, val):
        if self.has_ref_lineout == False: #do nothing if we already have the lineout
            if not self.beam_ref:
                calibration_message(self, getattr(self, "reference_status", "Save BeamRef in this group, then reopen this draft."))
                return
            if self.beam_ref != "": #If a beam ref has been passed in
                ref_data_path = os.path.join(self.beam_ref, "lineouts.csv")
                ref_data_path = os.path.abspath(ref_data_path)
                if not os.path.exists(ref_data_path):
                    calibration_message(self, "BeamRef lineouts not saved. Open BeamRef in the group and save time calibration.")
                    return  # Or show a GUI message
                ref_data = pd.read_csv(ref_data_path)
            self.lineout_ax.plot(ref_data.time, ref_data.beam, label = "Reference Beam")
            self.lineout_ax.plot(ref_data.time, ref_data.fiducial, label = "Reference Fiducial")
            self.lineout_ax.legend()
            self.has_ref_lineout = True
            self.fig.canvas.draw_idle()

    def click_apply_beam_calibration(self, val):
        if self.beam_calibration_applied:
            print("Beam calibration already applied to this image.")
            return
        correction_path = os.path.join(self.beam_ref, "correction.csv")
        if not self.beam_ref or not os.path.exists(self.beam_ref):
            calibration_message(self, getattr(self, "reference_status", "Save a compatible BeamRef, then reopen this draft."))
            return
        correction_path = os.path.abspath(correction_path)
        if not os.path.exists(correction_path):
            calibration_message(self, "BeamRef correction not saved. Open BeamRef in the group and save calibration.")
            return
        try:
            calibration = ImageCorrection(correction_path)
        except Exception as e:
            print(f"Failed to load correction: {e}")
            return
        self.img.apply_correction(calibration)
        self.img.show_data(self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        self.fig.canvas.draw_idle()
        self.beam_calibration_applied = True
        self._applied_beam_signature = _file_digest(correction_path)
        calibration_message(self, "Beam calibration applied.")

    def click_add_shear(self, val):
        """
        Add a shear line to the plot for reference
        """
        self.shear_line = self.img_ax.plot(self.img.time, np.tan(np.radians(self.shear_slider.val))*np.arange(len(self.img.time))*self.img.space_per_pixel + (self.img.space.max() - self.img.space.min())/2, color = "yellow", lw = 2, path_effects=[pe.Stroke(linewidth=5, foreground='k'), pe.Normal()])
        self.has_shear_line = True
        self.fig.canvas.draw_idle()

    def click_shear(self, val):
        if not self.beam_calibration_applied:
            calibration_message(self, "Apply Beam Calibration before shearing.")
            return
        if self.has_shear_line == True:
            self._shear_steps = getattr(self, "_shear_steps", []) + [-float(self.shear_slider.val)]
            self.img.shear_data(angle = -self.shear_slider.val)
            self.img.show_data(self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
            self.sheared_angle += -self.shear_slider.val
            print(self.sheared_angle)
        self.fig.canvas.draw_idle()

    def update_shear_slider(self, val):
        if self.has_shear_line == True:
            self.shear_line[0].set_ydata(np.tan(np.radians(self.shear_slider.val))*np.arange(len(self.img.time))*self.img.space_per_pixel+ (self.img.space.max() - self.img.space.min())/2)
        self.fig.canvas.draw_idle()

    def click_center_time(self, val):
        self.img.set_time_to_zero(self.time_shift_slider.val)
        self.img.show_data(ax = self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        fiducial_lineout = self.img.take_lineout(self.fiducial_slider.val[0], self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)
        self.fiducial_lineout.set_xdata(self.img.time)
        self.fiducial_lineout.set_ydata(fiducial_lineout/fiducial_lineout.max())
        self.img_ax.set_xlim(self.img.time.min(), self.img.time.max())
        self.img_ax.set_ylim(self.img.space.min(), self.img.space.max())
        self.time_shift_slider.set_val(0)
        self.fig.canvas.draw_idle()

    def click_save_time_calibration(self, val):
        if not self.beam_calibration_applied:
            calibration_message(self, "Apply Beam Calibration before saving ShotRef.")
            return
        try:
            signature = _saved_reference_signature(self, shot=False)
        except (OSError, ValueError) as exc:
            calibration_message(self, str(exc))
            return False
        fiducial_lineout = self.img.take_lineout(self.fiducial_slider.val[0], self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        peak = fiducial_lineout.max()
        if not np.isfinite(peak) or peak <= 0:
            calibration_message(self, "Invalid fiducial lineout. Check fiducial bounds before saving.")
            return False
        fiducial_lineout = fiducial_lineout/peak
        if not np.all(np.isfinite(fiducial_lineout)):
            calibration_message(self, "Invalid fiducial lineout. Check fiducial bounds before saving.")
            return False
        df = pd.DataFrame({"time":self.img.time, "fiducial": fiducial_lineout})
        df.to_csv(f"{self.folder}/time.csv")
        info = pd.DataFrame(
            {"beam_ref":[self.beam_ref], 
            "shear": [self.sheared_angle],
             "shear_steps": [json.dumps(getattr(self, "_shear_steps", []))],
             "reference_signature": [signature],
            "fname": [self.img.fname]
            }
            )
        info.to_csv(f"{self.folder}/info.csv", index=False)
        self.save_progress()
        calibration_message(self, "Calibration saved: time.csv and info.csv.")
        return True

    def set_sliders(self):
        self.colormap_slider.on_changed(self.update_colormap_slider)
        self.fiducial_slider.on_changed(self.update_fiducial_bounds)
        self.shear_slider.on_changed(self.update_shear_slider)
        self.time_shift_slider.on_changed(self.update_time_shift_slider)

    def set_buttons(self):
        self.add_shear_button.on_clicked(self.click_add_shear)
        self.shear_button.on_clicked(self.click_shear)
        self.beam_calibration_lineout_button.on_clicked(self.click_get_ref_lineout)
        self.beam_calibration_button.on_clicked(self.click_apply_beam_calibration)
        self.center_time_button.on_clicked(self.click_center_time)
        self.save_time_calibration_button.on_clicked(self.click_save_time_calibration)

    def get_state_dict(self):
        return {
            "colormap_slider_min": self.colormap_slider.val[0],
            "colormap_slider_max": self.colormap_slider.val[1],
            "time_shift_slider": self.time_shift_slider.val,
            "fiducial_slider_min": self.fiducial_slider.val[0],
            "fiducial_slider_max": self.fiducial_slider.val[1],
            "shear_slider": self.shear_slider.val,
            "beam_ref": getattr(self, "beam_ref", ""),
        }

    def set_state_from_dict(self, state):
        try:
            self.colormap_slider.set_val([float(state["colormap_slider_min"]), float(state["colormap_slider_max"])])
            self.time_shift_slider.set_val(float(state["time_shift_slider"]))
            self.fiducial_slider.set_val([float(state["fiducial_slider_min"]), float(state["fiducial_slider_max"])])
            self.shear_slider.set_val(float(state["shear_slider"]))
            # GUI instance metadata pins the reference. An old progress CSV
            # must not replace it (or undo a newly associated draft reference).
            if "beam_ref" in state and not os.path.isfile(os.path.join(self.folder, "info.xlsx")):
                saved_ref = state["beam_ref"]
                if isinstance(saved_ref, str) and os.path.isdir(saved_ref):
                    self.beam_ref = saved_ref
        except Exception as e:
            print(f"Error loading progress: {e}")


    def save_progress(self):
        state = self.get_state_dict()
        df = pd.DataFrame([state])
        progress_path = os.path.join(self.folder, "progress.csv")
        df.to_csv(progress_path, index=False)

    def save_and_exit(self):
        self.save_progress()
        callback = getattr(self, "return_to_group", None)
        if callback:
            callback()
        else:
            plt.close(self.fig)

    def load_progress(self):
        progress_path = os.path.join(self.folder, "progress.csv")
        if os.path.exists(progress_path):
            df = pd.read_csv(progress_path)
            if not df.empty:
                self.set_state_from_dict(df.iloc[0].to_dict())

    def show_plot(self):
        _restore_calibrated_image(self, "shotref")
        self.initialize_plot()
        if self.showing_visar == False:
            self.plot_visar()
        if self.showing_lineout == False:
            self.plot_initial_lineouts()
        self.set_sliders()
        self.set_buttons()
        self.load_progress()
        if getattr(self, "_restored_calibration", False):
            self.click_get_ref_lineout(None)
            self.img_ax.set_xlim(self.img.time.min(), self.img.time.max())
            self.img_ax.set_ylim(self.img.space.min(), self.img.space.max())
        if getattr(self, "_restore_warning", ""):
            calibration_message(self, self._restore_warning)
        elif not getattr(self, "_restored_calibration", False) and getattr(self, "reference_status", ""):
            calibration_message(self, self.reference_status)
        plt.show()
    
class ShotAligner:
    """
    Class for aligning a shot ref
    """
    def __init__(self, img:VISARImage, go_to_analysis_callback=None):
        self.img = img
        self.name = os.path.splitext(os.path.basename(img.fname))[0]
        self.showing_visar = False
        self.showing_lineout = False
        self.beam_ref = ""
        self.folder = ""
        self.shot_ref = ""
        self.has_shear_line = False
        self.sheared_angle = 0
        self.has_ref_lineout = 0
        self.has_phase = False
        self.beam_calibration_applied = False
        self.go_to_analysis_callback = go_to_analysis_callback

    def initialize_plot(self):
        self.fig = plt.figure(figsize = (10, 8))
        gs = GridSpec(3, 1, figure = self.fig)

        #create axes
        self.img_ax = self.fig.add_subplot(gs[:2, 0])
        self.img_ax.set_title(f"Time & Space Calibration: {self.name}")
        self.lineout_ax = self.fig.add_subplot(gs[2,0])
        plt.setp(self.img_ax.get_xticklabels(), visible=False)

        #Label timing sections
        self.fig.text(0.85, 0.65, "Shearing", size = "large", weight = "bold")
        self.fig.text(0.85, 0.52, "Timing", size = "large", weight = "bold")
        self.fig.text(0.85, 0.85, "Beam\nReference", size = "large", weight = "bold")

        #create room for buttons
        self.fig.subplots_adjust(right = 0.8, bottom = 0.2)

        #create shearing button axes
        self.shear_button_ax = self.fig.add_axes([0.82, 0.57, 0.14, 0.07])

        #create shearing buttons
        self.shear_button = Button(self.shear_button_ax, label = "Do Shear\nFrom Ref")

        #bottom sliders
        self.colormap_slider_ax = self.fig.add_axes([0.15, 0.1, 0.45, 0.03])
        self.time_shift_slider_ax = self.fig.add_axes([0.15, 0.06, 0.45, 0.03])
        self.fiducial_slider_ax = self.fig.add_axes([0.15, 0.02, 0.45, 0.03])
        self.colormap_slider = RangeSlider(self.colormap_slider_ax, "Heatmap\nThreshold", self.img.data.min(), self.img.data.max())
        self.time_shift_slider = Slider(self.time_shift_slider_ax, "Time Shift", -self.img.sweep_speed/2, self.img.sweep_speed/2, valinit = 0)
        self.fiducial_slider = RangeSlider(self.fiducial_slider_ax, "Fiducial Bounds", valmin = self.img.space.min(), valmax = self.img.space.max())

        #timing buttons
        self.save_time_calibration_ax = self.fig.add_axes([0.81, 0.145, 0.17, 0.05])
        self.center_time_ax = self.fig.add_axes([0.82, 0.44, 0.14,0.07])
        self.save_time_calibration_button = Button(self.save_time_calibration_ax, "Save Calibration", color = "salmon")
        self.center_time_button = Button(self.center_time_ax, "Center Time")

        #Beam Calibration Buttons
        self.beam_calibration_button_ax = self.fig.add_axes([0.82, 0.77, 0.14, 0.07])
        self.beam_calibration_lineout_button_ax = self.fig.add_axes([0.82, 0.69, 0.14, 0.07])
        self.beam_calibration_button = Button(self.beam_calibration_button_ax, "Apply Beam\nCalibration")
        self.beam_calibration_lineout_button = Button(self.beam_calibration_lineout_button_ax, "Get Ref\nLineout")

        #breakout time slider & button
        self.breakout_time_button_ax = self.fig.add_axes([0.81, 0.205, 0.17, 0.04])
        self.breakout_time_button = Button(self.breakout_time_button_ax, "Mark Breakout Time")
        self.breakout_time_button.on_clicked(self.click_mark_breakout)
        self.breakout_time_slider_ax = self.fig.add_axes([0.85, 0.28, 0.03, 0.12])
        self.breakout_time_slider = Slider(self.breakout_time_slider_ax, "$t_{breakout}$", valmin = self.img.time.min(), valmax = self.img.time.max(), valinit = self.img.time.min(), orientation = "vertical")
        self.breakout_uncertainty_ax = self.fig.add_axes([0.91, 0.28, 0.03, 0.12])
        self.breakout_uncertainty_slider = Slider(self.breakout_uncertainty_ax, "$\sigma$", valmin = 0, valmax = 2, valinit = 0, orientation = "vertical")

        # Add "Go to Analysis" Button
        self.go_to_analysis_ax = self.fig.add_axes([0.81, 0.02, 0.17, 0.05])
        self.go_to_analysis_button = Button(self.go_to_analysis_ax, "Go to Analysis", color="lightgreen")
        self.go_to_analysis_button.on_clicked(self.click_go_to_analysis)
        self.save_progress_ax = self.fig.add_axes([0.81, 0.085, 0.17, 0.05])
        self.save_progress_button = Button(self.save_progress_ax, "Save & Exit")
        self.save_progress_button.on_clicked(lambda event: self.save_and_exit())

    def plot_initial_lineouts(self):
        """
        Plots lineouts and fiducial bounds
        """
        self.breakout = self.img_ax.plot([self.breakout_time_slider.val, self.breakout_time_slider.val], [self.img.space.min(), self.img.space.max()], color = "lime")
        self.breakout_uncertainty = self.img_ax.fill_betweenx(self.img.space, self.breakout_time_slider.val - self.breakout_uncertainty_slider.val, self.breakout_time_slider.val + self.breakout_uncertainty_slider.val, color = "lime", alpha = 0.5)
        self.fiducial_lower = self.img_ax.axhline([self.fiducial_slider.val[0]], xmin = self.img.time.min(), xmax = self.img.time.max(), color = "lime", label = "Fiducial Bounds")
        self.fiducial_upper = self.img_ax.axhline([self.fiducial_slider.val[1]], xmin = self.img.time.min(), xmax = self.img.time.max(), color = "lime")
        fiducial_lineout = self.img.take_lineout(min = self.fiducial_slider.val[0], max = self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        self.fiducial_lineout = self.lineout_ax.plot(self.img.time, fiducial_lineout/fiducial_lineout.max(), label = "Fiducial")[0]
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)
        self.showing_lineout = True

    def update_fiducial_bounds(self, val):
        vmin, vmax = val
        self.fiducial_lower.set_ydata([vmin, vmin])
        self.fiducial_upper.set_ydata([vmax, vmax])
        fiducial_lineout = self.img.take_lineout(vmin, vmax)
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        self.fiducial_lineout.set_xdata(self.img.time)
        self.fiducial_lineout.set_ydata(fiducial_lineout/fiducial_lineout.max())
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)

    def set_beam_ref_folder(self, folder):
        self.beam_ref = folder

    def set_shot_ref_folder(self, folder):
        self.shot_ref = folder

    def set_folder(self, folder):
        self.folder = folder

    def plot_visar(self):
        self.img.show_data(ax = self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        self.showing_visar = True

    def update_colormap_slider(self, val):
        self.img.update_heatmap_threshold(vmin = val[0], vmax = val[1])
        self.fig.canvas.draw_idle()

    def update_time_shift_slider(self, val):
        fiducial_lineout = self.img.take_lineout(self.fiducial_slider.val[0], self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)
        self.fiducial_lineout.set_xdata(self.img.time - val)
        self.fiducial_lineout.set_ydata(fiducial_lineout/fiducial_lineout.max())
        self.fig.canvas.draw_idle()

    def update_breakout_time(self):
        """
        Updates the breakout time plots
        """
        self.breakout[0].set_xdata([self.breakout_time_slider.val]*2)
        self.breakout_uncertainty.remove()
        self.breakout_uncertainty = self.img_ax.fill_betweenx(self.img.space, self.breakout_time_slider.val - self.breakout_uncertainty_slider.val, self.breakout_time_slider.val + self.breakout_uncertainty_slider.val, color = "lime", alpha = 0.5)

    def update_breakout_sliders(self, val):
        self.update_breakout_time()
        self.fig.canvas.draw_idle()

    def click_mark_breakout(self, event):
        self.update_breakout_time()
        self.fig.canvas.draw_idle()
        calibration_message(self, "Breakout marker set. Save Calibration to record time and uncertainty.")

    def click_get_ref_lineout(self, val):
        if self.has_ref_lineout == False: #do nothing if we already have the lineout
            if not self.beam_ref:
                calibration_message(self, getattr(self, "reference_status", "Save BeamRef in this group, then reopen this draft."))
                return
            if self.beam_ref != "": #If a beam ref has been passed in
                ref_data_path = os.path.join(self.beam_ref, "lineouts.csv")
                ref_data_path = os.path.abspath(ref_data_path)
                if not os.path.exists(ref_data_path):
                    calibration_message(self, "BeamRef lineouts not saved. Open BeamRef in the group and save time calibration.")
                    return  # Or show a GUI message
                ref_data = pd.read_csv(ref_data_path)
            self.lineout_ax.plot(ref_data.time, ref_data.beam, label = "Reference Beam")
            self.lineout_ax.plot(ref_data.time, ref_data.fiducial, label = "Reference Fiducial")
            self.lineout_ax.legend()
            self.has_ref_lineout = True
            self.fig.canvas.draw_idle()

    def click_apply_beam_calibration(self, val):
        if self.beam_calibration_applied:
            print("Beam calibration already applied to this image.")
            return
        correction_path = os.path.join(self.beam_ref, "correction.csv")
        
        if not self.beam_ref or not os.path.exists(self.beam_ref):
            calibration_message(self, getattr(self, "reference_status", "Save a compatible BeamRef, then reopen this draft."))
            return
        correction_path = os.path.abspath(correction_path)
        if not os.path.exists(correction_path):
            calibration_message(self, "BeamRef correction not saved. Open BeamRef in the group and save calibration.")
            return
        try:
            calibration = ImageCorrection(correction_path)
        except Exception as e:
            print(f"Failed to load correction: {e}")
            return
        self.img.apply_correction(calibration)
        self.img.show_data(self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        self.fig.canvas.draw_idle()
        self.beam_calibration_applied = True
        self._applied_beam_signature = _file_digest(correction_path)
        calibration_message(self, "Beam calibration applied.")

    def click_shear(self, val):
        if not self.beam_calibration_applied:
            calibration_message(self, "Apply Beam Calibration before applying ShotRef shear.")
            return
        if not self.shot_ref:
            calibration_message(self, getattr(self, "reference_status", "Save a compatible ShotRef, then reopen Shot."))
            return
        path = os.path.join(self.shot_ref, "info.csv")
        if not os.path.isfile(path):
            calibration_message(self, "ShotRef calibration not saved. Return to the group and save ShotRef.")
            return
        try:
            info = pd.read_csv(path).iloc[0]
            normal = lambda p: os.path.normcase(os.path.abspath(str(p)))
            if normal(info.get("beam_ref", "")) != normal(self.beam_ref):
                raise ValueError("ShotRef uses a different BeamRef.")
            angle = float(info["shear"])
            if not np.isfinite(angle):
                raise ValueError("Invalid shear angle.")
            if getattr(self, "shot_shear_applied", False):
                print("ShotRef shear already applied to this image.")
                return
            self.img.shear_data(angle=angle)
            self.shot_shear_applied = True
            self._applied_shotref_signature = _file_digest(path)
            calibration_message(self, "ShotRef shear applied.")
            self.img.show_data(self.img_ax, minmax=(self.colormap_slider.val[0], self.colormap_slider.val[1]))
            self.fig.canvas.draw_idle()
        except Exception as e:
            print(f"Cannot apply ShotRef shear: {e}")

    def click_center_time(self, val):
        self.img.set_time_to_zero(self.time_shift_slider.val)
        self.img.show_data(ax = self.img_ax, minmax = (self.colormap_slider.val[0], self.colormap_slider.val[1]))
        fiducial_lineout = self.img.take_lineout(self.fiducial_slider.val[0], self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        chop = [int(0.1*len(self.img.time)), int(0.9*len(self.img.time))]
        ymin =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).min()
        ymax =  (fiducial_lineout[chop[0]:chop[1]]/fiducial_lineout.max()).max()
        self.lineout_ax.set_ylim(ymin, ymax)
        self.fiducial_lineout.set_xdata(self.img.time)
        self.fiducial_lineout.set_ydata(fiducial_lineout/fiducial_lineout.max())
        self.breakout_time_slider.valmin = self.img.time.min() - self.time_shift_slider.val
        self.breakout_time_slider.valmax = self.breakout_time_slider.valmin + (self.img.time.max() - self.img.time.min())*0.9
        self.breakout_time_slider.set_val(self.breakout_time_slider.valmin)
        self.breakout_time_slider_ax.set_ylim(self.breakout_time_slider.valmin, self.breakout_time_slider.valmax)
        self.breakout_time_slider.val = self.breakout_time_slider.val - self.time_shift_slider.val
        self.update_breakout_time()
        self.img_ax.set_xlim(self.img.time.min(), self.img.time.max())
        self.img_ax.set_ylim(self.img.space.min(), self.img.space.max())
        self.time_shift_slider.set_val(0)
        self.fig.canvas.draw_idle()

    def click_save_time_calibration(self, val):
        if not self.beam_calibration_applied or not getattr(self, "shot_shear_applied", False):
            calibration_message(self, "Apply Beam Calibration and Do Shear From Ref before saving.")
            return
        try:
            signature = _saved_reference_signature(self, shot=True)
        except (OSError, ValueError) as exc:
            calibration_message(self, str(exc))
            return False
        fiducial_lineout = self.img.take_lineout(self.fiducial_slider.val[0], self.fiducial_slider.val[1])
        fiducial_lineout = fiducial_lineout - np.median(fiducial_lineout)
        peak = fiducial_lineout.max()
        if not np.isfinite(peak) or peak <= 0:
            calibration_message(self, "Invalid fiducial lineout. Check fiducial bounds before saving.")
            return False
        fiducial_lineout = fiducial_lineout/peak
        if not np.all(np.isfinite(fiducial_lineout)):
            calibration_message(self, "Invalid fiducial lineout. Check fiducial bounds before saving.")
            return False
        df = pd.DataFrame({"time":self.img.time, "fiducial": fiducial_lineout})
        df.to_csv(f"{self.folder}/time.csv")
        info = pd.DataFrame({"beam_ref":[self.beam_ref], 
                             "shot_ref": [self.shot_ref],
                             "reference_signature": [signature],
                             "breakout_time": [float(self.breakout_time_slider.val)],
                             "breakout_uncertainty": [float(self.breakout_uncertainty_slider.val)], 
                             "fname": [self.img.fname],
                             "sweep_speed": [self.img.sweep_speed],
                             "slit_size": [self.img.slit_size]})
        info.to_csv(f"{self.folder}/info.csv", index=False)
        self.save_progress()
        calibration_message(self, "Calibration saved: time.csv and info.csv.")
        return True

    def set_sliders(self):
        self.colormap_slider.on_changed(self.update_colormap_slider)
        self.fiducial_slider.on_changed(self.update_fiducial_bounds)
        self.time_shift_slider.on_changed(self.update_time_shift_slider)
        self.breakout_time_slider.on_changed(self.update_breakout_sliders)
        self.breakout_uncertainty_slider.on_changed(self.update_breakout_sliders)

    def set_buttons(self):
        self.shear_button.on_clicked(self.click_shear)
        self.beam_calibration_lineout_button.on_clicked(self.click_get_ref_lineout)
        self.beam_calibration_button.on_clicked(self.click_apply_beam_calibration)
        self.center_time_button.on_clicked(self.click_center_time)
        self.save_time_calibration_button.on_clicked(self.click_save_time_calibration)
        # self.go_to_analysis_button.on_clicked(self.click_go_to_analysis)

    def get_state_dict(self):
        return {
            "colormap_slider_min": self.colormap_slider.val[0],
            "colormap_slider_max": self.colormap_slider.val[1],
            "time_shift_slider": self.time_shift_slider.val,
            "fiducial_slider_min": self.fiducial_slider.val[0],
            "fiducial_slider_max": self.fiducial_slider.val[1],
            "beam_ref": getattr(self, "beam_ref", ""),
            "breakout_time": self.breakout_time_slider.val,
            "breakout_uncertainty": self.breakout_uncertainty_slider.val,
        }

    def set_state_from_dict(self, state):
        try:
            self.colormap_slider.set_val([float(state["colormap_slider_min"]), float(state["colormap_slider_max"])])
            self.time_shift_slider.set_val(float(state["time_shift_slider"]))
            self.fiducial_slider.set_val([float(state["fiducial_slider_min"]), float(state["fiducial_slider_max"])])
            if "breakout_time" in state and pd.notna(state["breakout_time"]):
                self.breakout_time_slider.set_val(float(state["breakout_time"]))
            if "breakout_uncertainty" in state and pd.notna(state["breakout_uncertainty"]):
                self.breakout_uncertainty_slider.set_val(float(state["breakout_uncertainty"]))
            # GUI instance metadata pins the reference. An old progress CSV
            # must not replace it (or undo a newly associated draft reference).
            if "beam_ref" in state and not os.path.isfile(os.path.join(self.folder, "info.xlsx")):
                saved_ref = state["beam_ref"]
                if isinstance(saved_ref, str) and os.path.isdir(saved_ref):
                    self.beam_ref = saved_ref
        except Exception as e:
            print(f"Error loading progress: {e}")


    def save_progress(self):
        state = self.get_state_dict()
        df = pd.DataFrame([state])
        progress_path = os.path.join(self.folder, "progress.csv")
        df.to_csv(progress_path, index=False)

    def save_and_exit(self):
        self.save_progress()
        callback = getattr(self, "return_to_group", None)
        if callback:
            callback()
        else:
            plt.close(self.fig)

    def load_progress(self):
        progress_path = os.path.join(self.folder, "progress.csv")
        if os.path.exists(progress_path):
            df = pd.read_csv(progress_path)
            if not df.empty:
                self.set_state_from_dict(df.iloc[0].to_dict())
                
    def show_plot(self):
        _restore_calibrated_image(self, "shot")
        self.initialize_plot()
        if self.showing_visar == False:
            self.plot_visar()
        if self.showing_lineout == False:
            self.plot_initial_lineouts()
        self.set_sliders()
        self.set_buttons()
        self.load_progress()
        if getattr(self, "_restored_calibration", False):
            self.click_get_ref_lineout(None)
            self.img_ax.set_xlim(self.img.time.min(), self.img.time.max())
            self.img_ax.set_ylim(self.img.space.min(), self.img.space.max())
        if getattr(self, "_restore_warning", ""):
            calibration_message(self, self._restore_warning)
        elif not getattr(self, "_restored_calibration", False) and getattr(self, "reference_status", ""):
            calibration_message(self, self.reference_status)
        plt.show()


    def click_go_to_analysis(self, event):
        folder = self.folder
        callback = self.go_to_analysis_callback
        if not self.beam_ref or not self.shot_ref:
            calibration_message(self, "BeamRef and ShotRef must be assigned first.")
            return

        if callback and folder and self.click_save_time_calibration(event):
            callback(folder)


class AnalysisPlot:
    """
    Class for performing the actual analysis once everything has been calibrated
    """
    def __init__(self, shot_folder, apply_beam_correction:bool = True):
        self.shot_folder = os.fspath(shot_folder)
        self.open_shot(apply_beam_correction)
        self._input_fingerprint = self._calibration_fingerprint()
        self.showing_visar = False
        self.showing_phase_region = False
        self.has_fft_lineout = False
        self.transformed = False
        self.has_phase = False
        self.gauss_applied = False
        self.median_applied = False
        self.median_x = np.nan
        self.median_y = np.nan
        self.normalized = False
        self.phase_zeroed = False
        self.vpf_applied = False

    def open_shot(self, apply_beam_correction:bool=True):
        if not os.path.exists(self.shot_folder):
            raise Exception("Folder path not valid")
        try:
            self.time = pd.read_csv(f"{self.shot_folder}/time.csv")
            self.info = pd.read_csv(f"{self.shot_folder}/info.csv")
        except:
            raise Exception(f"Shot folder {self.shot_folder} could not be read")
        self.ref_folder = self.info["shot_ref"].values[0]
        if not self.ref_folder or str(self.ref_folder).lower() in ['nan', '', 'none']:
            raise Exception("ShotRef folder not set for this analysis. Please ensure the reference is selected and available.")
        self.beam_folder = self.info["beam_ref"].values[0]
        _check_saved_references(self.shot_folder, self.beam_folder, self.ref_folder)
        fname = self.info["fname"].values[0]
        self.sweep_speed = self.info["sweep_speed"].values[0]
        self.slit_size = self.info["slit_size"].values[0]
        self.ref_info = pd.read_csv(f"{self.ref_folder}/info.csv")
        self.shear_angle = self.ref_info["shear"].values[0]
        self.correction = ImageCorrection(f"{self.beam_folder}/correction.csv")
        self.img = VISARImage(fname, sweep_speed = self.sweep_speed, slit_size = self.slit_size)
        print("\n\n\n====\n\n\n")
        if apply_beam_correction == True:
            self.img.apply_correction(self.correction) #apply beam correction
        self.img.shear_data(self.shear_angle) #apply shear from shot ref
        self.img.align_time(self.time.time)
        
    def initialize_plot(self):
        self.name = os.path.splitext(os.path.basename(self.img.fname))[0]
        gs = GridSpec(3, 2, width_ratios = [1, 1], height_ratios = [5, 2, 2])
        self.fig = plt.figure(figsize = (8, 8))

        self.img_ax = self.fig.add_subplot(gs[0])
        self.phase_ax = self.fig.add_subplot(gs[1])
        self.fourier_lineout_ax = self.fig.add_subplot(gs[4])
        self.velocity_lineout_ax = self.fig.add_subplot(gs[5])
        #self.fig.subplots_adjust(bottom = 0.3)

        #Label sections
        self.fig.text(0.12, 0.46, "Phase Region", size = "medium", weight = "bold")
        self.fig.text(0.12, 0.33, "Fourier Controls", size = "medium", weight = "bold")
        self.fig.text(0.77, 0.47, "Filtering", size = "medium", weight = "bold")

        #phase region sliders
        min_time = (self.img.time.max() - self.img.time.min())*0.2 + self.img.time.min()
        max_time = (self.img.time.max() - self.img.time.min())*0.8 + self.img.time.min()
        min_space = (self.img.space.max() - self.img.space.min())*0.2 + self.img.space.min()
        max_space = (self.img.space.max() - self.img.space.min())*0.8 + self.img.space.min()
        self.x_slider_ax = self.fig.add_axes([0.16, 0.42, 0.2, 0.03])
        self.x_slider = RangeSlider(self.x_slider_ax, "x bounds", self.img.time.min(), self.img.time.max(), valinit = [min_time, max_time])
        self.y_slider_ax = self.fig.add_axes([0.16, 0.39, 0.2, 0.03])
        self.y_slider = RangeSlider(self.y_slider_ax, "y bounds", self.img.space.min(), self.img.space.max(), valinit = [min_space, max_space])
        self.ref_slider_ax = self.fig.add_axes([0.16, 0.36, 0.2, 0.03])
        self.ref_slider = RangeSlider(self.ref_slider_ax, "Ref Bounds", min_time, max_time, valinit = [min_time, min_time + self.img.time_resolution*30])

        #fft slider
        self.fft_slider_ax = self.fig.add_axes([0.16, 0.29, 0.2, 0.03])
        self.fft_slider = RangeSlider(self.fft_slider_ax, "Filter", 0, 1)
        
        #fft buttons
        self.fft_button_ax = self.fig.add_axes([0.1, 0.255, 0.09, 0.03])
        self.fft_button = Button(self.fft_button_ax, label = "Get FFT")
        self.filter_button_ax = self.fig.add_axes([0.23, 0.255, 0.09, 0.03])
        self.filter_button = Button(self.filter_button_ax, label = "Filter")

        #phase buttons
        self.get_phase_button_ax = self.fig.add_axes([0.55, 0.43, 0.1, 0.05])
        self.get_phase_button = Button(self.get_phase_button_ax, "Get Phase")
        self.zero_phase_button_ax = self.fig.add_axes([0.55, 0.37, 0.1, 0.05])
        self.zero_phase_button = Button(self.zero_phase_button_ax, "Zero Phase")
        self.save_exit_ax = self.fig.add_axes([0.55, 0.31, 0.1, 0.05])
        self.save_exit_button = Button(self.save_exit_ax, "Save & Exit", color="salmon")
        self.save_exit_button.label.set_fontsize(9)
        self.view_filtered_ax = self.fig.add_axes([0.34, 0.255, 0.14, 0.03])
        self.view_filtered_button = Button(self.view_filtered_ax, "View Filtered")

        #velocity slider
        self.velo_slider_ax = self.fig.add_axes([0.62, 0.27, 0.25, 0.03])
        self.velo_slider = RangeSlider(self.velo_slider_ax, "Lineout\n Bounds", 0, 1)

        #Filtering info
        self.gaussian_filter_ax = self.fig.add_axes([0.75, 0.42, 0.08, 0.03])
        self.gaussian_filter_button = Button(self.gaussian_filter_ax, "Gauss")  
        self.median_filter_ax = self.fig.add_axes([0.75, 0.38, 0.08, 0.03])
        self.median_filter_button = Button(self.median_filter_ax, "Median")  
        self.median_x_entry_ax = self.fig.add_axes([0.86, 0.38, 0.04, 0.03])
        self.median_y_entry_ax = self.fig.add_axes([0.93, 0.38, 0.04, 0.03])
        self.median_x_entry = TextBox(self.median_x_entry_ax, "x ", initial = "1")
        self.median_y_entry = TextBox(self.median_y_entry_ax, "y ", initial = "1")

        #vpf entry box
        self.vpf_entry_ax = self.fig.add_axes([0.62, 0.23, 0.1, 0.03])
        self.vpf_box = TextBox(self.vpf_entry_ax, "", "1", color = "salmon")
        self.vpf = float(self.vpf_box.text)
        self.vpf_button_ax = self.fig.add_axes([0.57, 0.23, 0.04, 0.03])
        self.vpf_button = Button(self.vpf_button_ax, "VPF", color = "salmon")

        #title axes
        self.img_ax.set_title("Calibrated Image")
        self.phase_ax.set_title("Phase")
        self.fourier_lineout_ax.set_title("Fourier Transform")
        self.velocity_lineout_ax.set_title("Velocity")

        #Background Ref normalization button
        self.ref_norm_ax = self.fig.add_axes([0.66, 0.3, 0.2, 0.07])
        self.ref_norm_button = Button(self.ref_norm_ax, "Normalize\n to Ref", color = "aquamarine")

    def fft_plot_zoom_update(self, ax_instance):
        valmin, valmax = ax_instance.get_xlim()
        #update slider bounds
        self.fft_slider.valmin = valmin
        self.fft_slider.valmax = valmax
        #update slider ax bounds
        self.fft_slider_ax.set_xlim(valmin, valmax)
        slider_val = list(self.fft_slider.val)
        new_slider_val = slider_val
        if valmin < self.fft_slider.val[0]:
            new_slider_val[0] = valmin
        if valmax > self.fft_slider.val[1]:
            new_slider_val[1] = valmax
        self.fft_slider.set_val(new_slider_val)

    def show_visar(self):
        self.img.show_data(self.img_ax)
        self.showing_visar = True

    def show_phase_region(self):
        #Get bounds from the phase lineouts
        self.min_x = self.img_ax.plot([self.x_slider.val[0], self.x_slider.val[0]], [self.y_slider.val[0], self.y_slider.val[1]], color = "k")
        self.max_x = self.img_ax.plot([self.x_slider.val[1], self.x_slider.val[1]], [self.y_slider.val[0], self.y_slider.val[1]], color = "k")
        self.min_y = self.img_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.y_slider.val[0], self.y_slider.val[0]], color = "k")
        self.max_y = self.img_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.y_slider.val[1], self.y_slider.val[1]], color = "k")
        self.min_ref = self.img_ax.plot([self.x_slider.val[0], self.x_slider.val[0]], [self.y_slider.val[0], self.y_slider.val[1]], color = "lime")
        self.max_ref = self.img_ax.plot([self.ref_slider.val[1], self.ref_slider.val[1]], [self.y_slider.val[0], self.y_slider.val[1]], color = "lime")
        print(f"=====\n=====\n{self.y_slider.val}")
        self.showing_phase_region = True

    def update_x_slider(self, val):
        #update lines
        self.min_x[0].set_xdata([val[0], val[0]])
        self.max_x[0].set_xdata([val[1], val[1]])
        self.min_y[0].set_xdata([val[0], val[1]])
        self.max_y[0].set_xdata([val[0], val[1]])
        #update bounds on ref slider
        self.ref_slider.valmin = val[0]
        self.ref_slider.valmax = val[1]
        self.ref_slider_ax.set_xlim(val[0], val[1])
        if self.ref_slider.val[0] < val[0]:
            self.ref_slider.set_val([val[0], self.ref_slider.val[1]])
        if self.ref_slider.val[1] > val[1]:
            self.ref_slider.set_val([self.ref_slider.val[0], val[1]])
        self.fig.canvas.draw_idle()

    def update_y_slider(self, val):
        self.min_x[0].set_ydata([val[0], val[1]])
        self.max_x[0].set_ydata([val[0], val[1]])
        self.min_y[0].set_ydata([val[0], val[0]])
        self.max_y[0].set_ydata([val[1], val[1]])
        self.min_ref[0].set_ydata([val[0], val[1]])
        self.max_ref[0].set_ydata([val[0], val[1]])
        self.fig.canvas.draw_idle()

    def update_ref_slider(self, val):
        self.min_ref[0].set_xdata([val[0], val[0]])
        self.max_ref[0].set_xdata([val[1], val[1]])

    def update_fourier_slider(self, val):
        if self.has_fft_lineout == True:
            self.fourier_min[0].set_xdata([self.fft_slider.val[0], self.fft_slider.val[0]])
            self.fourier_min[0].set_ydata([self.ref_fft.min(), self.ref_fft.max()])
            self.fourier_max[0].set_xdata([self.fft_slider.val[1], self.fft_slider.val[1]])
            self.fourier_max[0].set_ydata([self.ref_fft.min(), self.ref_fft.max()])

    def update_velo_slider(self, val):
        if self.has_phase == True:
            self.min_phase_lineout[0].set_ydata([self.velo_slider.val[0], self.velo_slider.val[0]])
            self.max_phase_lineout[0].set_ydata([self.velo_slider.val[1], self.velo_slider.val[1]])
            min_loc = int((self.velo_slider.val[0] - self.y_slider.val[0])/self.img.space_per_pixel)
            max_loc = int((self.velo_slider.val[1] - self.y_slider.val[0])/self.img.space_per_pixel)
            if max_loc<=min_loc:return
            self.velocity = self.phase[min_loc:max_loc, :].mean(axis = 0)
            self.vpf_applied=False
            self.velocity_lineout_ax.set_ylim(self.velocity.min(), self.velocity.max())
            self.velo[0].set_ydata(self.velocity)
            self.velocity_lineout_ax.set_ylim(self.velocity.min(), self.velocity.max())

    def click_fft_button(self, val):
        self.transformed=False;self.has_phase=False
        self.gauss_applied=self.median_applied=self.normalized=self.phase_zeroed=self.vpf_applied=False
        self.phase_ax.clear();self.phase_ax.set_title('Phase')
        self.velocity_lineout_ax.clear();self.velocity_lineout_ax.set_title('Velocity')
        #get the fft from the reference region
        ref_lineout = self.img.take_vert_lineout(self.ref_slider.val[0], self.ref_slider.val[1], self.y_slider.val[0], self.y_slider.val[1])
        self.ref_lineout = ref_lineout
        print(ref_lineout.shape)
        fft_data = np.abs(fft(ref_lineout))
        self.initial_phase = np.angle(fft_data)
        self.ref_fft = fft_data
        freq = fftfreq(len(ref_lineout))
        self.freq = freq
        self.fft_slider.xmin = min(freq)
        self.fft_slider.xmax = max(freq)
        self.fft_slider.set_val(((max(freq) - min(freq))*0.2 + min(freq), (max(freq) - min(freq))*0.8 + min(freq)))
        if self.has_fft_lineout == False:
            self.fft = self.fourier_lineout_ax.plot(freq[:len(ref_lineout)//2], fft_data[0:len(ref_lineout)//2])
            self.fourier_min = self.fourier_lineout_ax.plot([self.fft_slider.val[0], self.fft_slider.val[0]], [fft_data.min(), fft_data.max()], color = "red")
            self.fourier_max = self.fourier_lineout_ax.plot([self.fft_slider.val[1], self.fft_slider.val[1]], [fft_data.min(), fft_data.max()], color = "red")
        else:
            self.fft[0].set_data(freq[:len(ref_lineout)//2], fft_data[0:len(ref_lineout)//2])
            self.fourier_min[0].set_xdata([self.fft_slider.val[0], self.fft_slider.val[0]])
            self.fourier_min[0].set_ydata([fft_data.min(), fft_data.max()])
            self.fourier_max[0].set_xdata([self.fft_slider.val[1], self.fft_slider.val[1]])
            self.fourier_max[0].set_ydata([fft_data.min(), fft_data.max()])
        self.fig.canvas.draw_idle()
        self.has_fft_lineout = True
        self._fft_region = self._region_signature()

    def click_filter_button(self, val):
        """
        Get the fourier transform for the VISAR data
        """
        if not self.has_fft_lineout or getattr(self, '_fft_region', None) != self._region_signature():
            calibration_message(self, 'Run Get FFT for the current region before filtering.')
            return
        #fourier_filter = np.multiply((self.freq < self.fft_slider.val[1]), (self.freq > self.fft_slider.val[0]))
        min_space = int((self.y_slider.val[0] - self.img.space.min())/self.img.space_per_pixel)
        max_space = int((self.y_slider.val[1] - self.img.space.min())/self.img.space_per_pixel)
        min_time = int((self.x_slider.val[0] - self.img.time.min())/self.img.time_resolution)
        max_time = int((self.x_slider.val[1] - self.img.time.min())/self.img.time_resolution)
        data_chunk = self.img.data[min_space:max_space, min_time:max_time]
        fft_ = fft(data_chunk, axis = 0)
        phase = np.angle(fft_)
        freq = np.abs(np.vstack([fftfreq(data_chunk.shape[1]) for i in range(data_chunk.shape[0])]))
        #print(freq.shape, fft_.shape)
        filter = np.logical_and(freq > self.fft_slider.val[0], freq < self.fft_slider.val[1])
        filtered_fft = fft_*filter
        freq = fftfreq(data_chunk.shape[0])
        filter_mask = np.logical_and(freq > self.fft_slider.val[0], freq < self.fft_slider.val[1])
        filtered_fft = fft_ * filter_mask[:,np.newaxis]
        #self.phase = np.angle(filtered_fft)

        self.phase = self.img.get_phase_igor(
            x_bounds=(self.x_slider.val[0],self.x_slider.val[1]),
            y_bounds=(self.y_slider.val[0], self.y_slider.val[1]),
            fband=(self.fft_slider.val[0], self.fft_slider.val[1]),
            angle_deg=0.0,          # or your shear/tilt if not already corrected upstream
            use_hann=True,
            vpf=1)

        #==
        #Before fix
        #self.phase = np.unwrap(np.angle(filtered_fft), axis=0)
        #self.phase = self.phase/(2*np.pi)
        #==

        #print(data_chunk.shape, self.phase.shape)
        #self.phase = self.phase - self.initial_phase[:, np.newaxis]
        self.original_phase = self.phase
        fourier_filtered_all = ifft(filtered_fft, n = data_chunk.shape[0], axis = 0).real
        fourier_filtered = fourier_filtered_all.real
        #get phase from the filtered chunk
        fft2 = fft(fourier_filtered, axis = 0)
        print(self.phase.shape)
        #self.phase = np.unwrap(np.angle(fft2), axis=0)/(2*np.pi)
        self.original_phase = self.phase
        print(self.phase.shape, fourier_filtered.shape)
        self.filtered_preview = fourier_filtered.copy()
        self._filter_region = self._region_signature()
        self._filter_band = tuple(map(float,self.fft_slider.val))
        self.transformed = True
        self.has_phase = False
        self.gauss_applied = self.median_applied = self.normalized = self.phase_zeroed = self.vpf_applied = False
        self.phase_ax.clear(); self.phase_ax.set_title("Phase")
        self.velocity_lineout_ax.clear(); self.velocity_lineout_ax.set_title("Velocity")
        self.view_filtered(None)

    def view_filtered(self, event):
        if not getattr(self, 'transformed', False) or not hasattr(self, 'filtered_preview'):
            calibration_message(self, 'Run Filter first.'); return
        if getattr(self, '_filter_region', None) != self._region_signature():
            calibration_message(self, 'The region changed; run Get FFT and Filter again.'); return
        fourier_filtered = self.filtered_preview
        fig = plt.figure()
        ax = fig.add_subplot(1, 2, 1); ax2 = fig.add_subplot(1, 2, 2)
        ax.set_title("Fourier Filtered"); ax2.set_title("Reference Lineout")
        X, Y = np.meshgrid(np.linspace(self.x_slider.val[0], self.x_slider.val[1], fourier_filtered.shape[1]+1), np.linspace(self.y_slider.val[0], self.y_slider.val[1], fourier_filtered.shape[0]+1))
        ax.pcolormesh(X, Y, fourier_filtered, cmap='magma')
        ax2.plot(np.linspace(self.y_slider.val[0], self.y_slider.val[1], len(self.ref_lineout)), self.ref_lineout)
        fig.show()

    def _region_signature(self):
        return tuple(float(v) for slider in (self.x_slider,self.y_slider,self.ref_slider) for v in slider.val)

    def initialize_velo_plot(self):
        """
        When we get the phase, we should also get the velocity lineout plot
        """
        phase_time = np.linspace(self.x_slider.val[0], self.x_slider.val[1], self.phase.shape[1])
        min_loc, max_loc = int(self.phase.shape[0]* 0.2), int(self.phase.shape[0]*0.8)
        min_loc_space = min_loc*self.img.space_per_pixel + self.y_slider.val[0]
        max_loc_space = max_loc*self.img.space_per_pixel + self.y_slider.val[0]
        self.velo_slider.valmin = self.y_slider.val[0]
        self.velo_slider.valmax = self.y_slider.val[1]
        self.velo_slider.set_val([min_loc_space, max_loc_space])
        self.velo_slider_ax.set_xlim([min_loc_space, max_loc_space])
        self.min_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[0], self.velo_slider.val[0]], c = "red")
        self.max_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[1], self.velo_slider.val[1]], c = "red")
        self.velocity = self.phase[min_loc:max_loc, :].mean(axis = 0)
        self.velocity = savgol_filter(self.velocity, window_length = int(len(self.img.time)/100), polyorder = 2)
        self.velo = self.velocity_lineout_ax.plot(phase_time, self.velocity)
        self.fig.canvas.draw_idle()

    def click_get_phase(self, val):
        """
        Gets phase from transformed data
        """
        if not self.transformed or self._filter_region != self._region_signature() or self._filter_band != tuple(map(float,self.fft_slider.val)):
            calibration_message(self, 'Run Get FFT and Filter for the current bounds before Get Phase.')
            return
        self.phase_ax.clear()
        self.phase_ax.set_title("Phase")
        self.velocity_lineout_ax.clear()
        self.velocity_lineout_ax.set_title("Velocity")
        if self.transformed == True:
            X, Y = np.meshgrid(np.linspace(self.x_slider.val[0], self.x_slider.val[1], self.phase.shape[1] + 1), np.linspace(self.y_slider.val[0], self.y_slider.val[1], self.phase.shape[0] + 1))
            self.phase_ax.pcolormesh(X, Y, self.original_phase, cmap = "viridis")
            self.initialize_velo_plot()
            self.has_phase = True
            self.vpf_applied = False
        self.fig.canvas.draw_idle()

    def click_gaussian_filter(self, val):
        if self.has_phase == True:
            self.phase = ndimage.gaussian_filter(self.phase, sigma = 2)
            self.phase_ax.clear()
            self.phase_ax.set_title("Phase")
            X, Y = np.meshgrid(np.linspace(self.x_slider.val[0], self.x_slider.val[1], self.phase.shape[1] + 1), np.linspace(self.y_slider.val[0], self.y_slider.val[1], self.phase.shape[0] + 1))
            vmin = int((self.velo_slider.val[0] - self.y_slider.val[0])/self.img.space_per_pixel)
            vmax = int((self.velo_slider.val[1] - self.y_slider.val[0])/self.img.space_per_pixel)
            self.velocity = self.phase[vmin:vmax, :].mean(axis = 0)
            self.phase_ax.pcolormesh(X, Y, self.phase, cmap = "viridis")
            self.velo[0].set_ydata(self.velocity)
            self.min_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[0], self.velo_slider.val[0]], color = "red")
            self.max_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[1], self.velo_slider.val[1]], color = "red")
            print("Gaussian filtered")
            self.gauss_applied = True
            self.vpf_applied = False
            self.fig.canvas.draw_idle()

    def click_median_filter(self, val):
        if self.has_phase == True:
            self.phase = ndimage.median_filter(self.phase, size = (int(self.median_x_entry.text), int(self.median_y_entry.text)))
            self.phase_ax.clear()
            self.phase_ax.set_title("Phase")
            X, Y = np.meshgrid(np.linspace(self.x_slider.val[0], self.x_slider.val[1], self.phase.shape[1] + 1), np.linspace(self.y_slider.val[0], self.y_slider.val[1], self.phase.shape[0] + 1))
            vmin = int((self.velo_slider.val[0] - self.y_slider.val[0])/self.img.space_per_pixel)
            vmax = int((self.velo_slider.val[1] - self.y_slider.val[0])/self.img.space_per_pixel)
            self.velocity = self.phase[vmin:vmax, :].mean(axis = 0)
            self.phase_ax.pcolormesh(X, Y, self.phase, cmap = "viridis")
            self.velo[0].set_ydata(self.velocity)
            self.min_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[0], self.velo_slider.val[0]], color = "red")
            self.max_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[1], self.velo_slider.val[1]], color = "red")
            print("Median filtered")
            self.vpf_applied = False
            self.median_applied = True
            self.median_x = self.median_x_entry.text
            self.median_y = self.median_y_entry.text
            self.fig.canvas.draw_idle()

    def click_zero_phase(self, val):
        if self.has_phase == True:
            minval = int((self.ref_slider.val[0] - self.x_slider.val[0])/self.img.time_resolution)
            maxval = int((self.ref_slider.val[1] - self.x_slider.val[0])/self.img.time_resolution)
            region=self.velocity[max(0,minval):min(len(self.velocity),maxval)]
            if region.size==0 or not np.all(np.isfinite(region)):
                calibration_message(self,'Select a nonempty finite zero-phase reference region.');return
            self.zero_phase = region.mean()
            self.phase -= self.zero_phase
            self.phase_ax.clear()
            self.phase_ax.set_title("Phase")
            X, Y = np.meshgrid(np.linspace(self.x_slider.val[0], self.x_slider.val[1], self.phase.shape[1] + 1), np.linspace(self.y_slider.val[0], self.y_slider.val[1], self.phase.shape[0] + 1))
            vmin = int((self.velo_slider.val[0] - self.y_slider.val[0])/self.img.space_per_pixel)
            vmax = int((self.velo_slider.val[1] - self.y_slider.val[0])/self.img.space_per_pixel)
            self.velocity = self.phase[vmin:vmax, :].mean(axis = 0)
            self.phase_ax.pcolormesh(X, Y, self.phase, cmap = "viridis")
            self.velo[0].set_ydata(self.velocity)
            self.min_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[0], self.velo_slider.val[0]], color = "red")
            self.max_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[1], self.velo_slider.val[1]], color = "red")
            print("Phase zeroed")
            self.phase_zeroed = True
            self.vpf_applied = False
            self.velocity_lineout_ax.set_ylim(self.velocity.min(), self.velocity.max())
            self.fig.canvas.draw_idle()

    def click_vpf(self, val):
        """
        Apply vpf correction upon click
        """
        if self.has_phase and self.vpf_applied == False:
            self.velocity = self.velocity * float(self.vpf_box.text)
            #self.velocity = (self.phase.mean(axis=0) / (2 * np.pi)) * self.vpf
        self.velo[0].set_ydata(self.velocity)
        self.velocity_lineout_ax.set_ylim(self.velocity.min(), self.velocity.max())
        self.fig.canvas.draw_idle()
        self.vpf_applied = True

    def _calibration_fingerprint(self):
        # Reject snapshots if any calibrated input was changed. Stream hashes to avoid loading TIFFs into memory.
        paths = [self.shot_folder+'/info.csv', self.shot_folder+'/time.csv',
                 str(self.ref_folder)+'/info.csv', str(self.beam_folder)+'/correction.csv',
                 str(self.img.fname), str(self.ref_info['fname'].iloc[0])]
        fingerprints=[]
        for path in paths:
            h=hashlib.sha256()
            with open(path,'rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
            fingerprints.append(h.hexdigest())
        return fingerprints

    def save_analysis_state(self):
        if self.has_fft_lineout and getattr(self,'_fft_region',None)!=self._region_signature():
            raise ValueError('Region changed since Get FFT. Run Get FFT again before saving.')
        if self.transformed and (getattr(self,'_filter_region',None)!=self._region_signature() or getattr(self,'_filter_band',None)!=tuple(map(float,self.fft_slider.val))):
            raise ValueError('Region or frequency band changed since Filter. Run Filter again before saving.')
        if self._calibration_fingerprint()!=self._input_fingerprint:
            raise ValueError('Calibration inputs changed while this analysis was open. Reopen before saving.')
        if self.has_phase and not np.isfinite(float(self.vpf_box.text)):
            raise ValueError('VPF must be numeric and finite.')
        flags={k:bool(getattr(self,k,False)) for k in ('has_fft_lineout','transformed','has_phase','gauss_applied','median_applied','normalized','phase_zeroed','vpf_applied')}
        state={'schema':1,'fingerprint':self._input_fingerprint,'flags':flags,
               'sliders':{k:list(map(float,getattr(self,k).val)) for k in ('x_slider','y_slider','ref_slider','fft_slider','velo_slider')},
               'texts':{k:getattr(self,k).text for k in ('median_x_entry','median_y_entry','vpf_box')},
               'median_x':str(self.median_x),'median_y':str(self.median_y),
               'fft_limits':list(map(float,self.fourier_lineout_ax.get_xlim()))}
        arrays={}
        if flags['has_fft_lineout']:
            for key in ('ref_lineout','ref_fft','initial_phase','freq'):arrays[key]=np.asarray(getattr(self,key))
        if flags['transformed']:
            for key in ('phase','original_phase','filtered_preview'):arrays[key]=np.asarray(getattr(self,key))
        if flags['has_phase']:arrays['velocity']=np.asarray(self.velocity)
        if hasattr(self,'zero_phase'):arrays['zero_phase']=np.asarray(self.zero_phase)
        # Write atomically; never pickle arbitrary objects.
        fd,tmp=tempfile.mkstemp(suffix='.npz',dir=self.shot_folder);os.close(fd)
        try:
            np.savez_compressed(tmp,metadata=np.asarray(json.dumps(state)),**arrays)
            os.replace(tmp,os.path.join(self.shot_folder,'analysis_state.npz'))
        finally:
            if os.path.exists(tmp):os.remove(tmp)

    def restore_analysis_state(self):
        path=os.path.join(self.shot_folder,'analysis_state.npz')
        if not os.path.isfile(path):return
        try:
            with np.load(path,allow_pickle=False) as data:
                state=json.loads(str(data['metadata'].item()))
                if state['schema']!=1 or state['fingerprint']!=self._calibration_fingerprint():
                    calibration_message(self,'Saved analysis is from different calibration inputs. Recalculate before saving.');return
                flags=state['flags']; sliders=state['sliders']
                arrays={k:data[k].copy() for k in data.files if k!='metadata'}
            needed=(['ref_lineout','ref_fft','initial_phase','freq'] if flags['has_fft_lineout'] else [])+(['phase','original_phase','filtered_preview'] if flags['transformed'] else [])+(['velocity'] if flags['has_phase'] else [])
            if not all(k in arrays for k in needed):raise ValueError('Incomplete snapshot')
            if flags['has_phase'] and (arrays['phase'].ndim!=2 or arrays['velocity'].shape!=(arrays['phase'].shape[1],)):raise ValueError('Saved phase and velocity dimensions do not match')
            for k in ('x_slider','y_slider','ref_slider'):
                getattr(self,k).set_val(sliders[k])
            self.update_x_slider(self.x_slider.val);self.update_y_slider(self.y_slider.val);self.update_ref_slider(self.ref_slider.val)
            # update_x_slider may have adjusted reference limits; restore exact bounds afterwards.
            self.ref_slider.set_val(sliders['ref_slider']);self.update_ref_slider(self.ref_slider.val)
            for k,v in state['texts'].items():getattr(self,k).set_val(v)
            for k,v in flags.items():setattr(self,k,v)
            for k,v in arrays.items():setattr(self,k,v)
            self.median_x=state['median_x'];self.median_y=state['median_y']
            if self.has_fft_lineout:
                n=len(self.ref_lineout)//2
                self.fft=self.fourier_lineout_ax.plot(self.freq[:n],self.ref_fft[:n])
                self.fourier_lineout_ax.set_xlim(*state['fft_limits'])
                lo,hi=state['fft_limits'];self.fft_slider.valmin=lo;self.fft_slider.valmax=hi
                self.fft_slider_ax.set_xlim(lo,hi)
                self.fft_slider.set_val(sliders['fft_slider'])
                self.fourier_min=self.fourier_lineout_ax.plot([self.fft_slider.val[0]]*2,[self.ref_fft.min(),self.ref_fft.max()],color='red')
                self.fourier_max=self.fourier_lineout_ax.plot([self.fft_slider.val[1]]*2,[self.ref_fft.min(),self.ref_fft.max()],color='red')
                self._fft_region=self._region_signature()
            else:self.fft_slider.set_val(sliders['fft_slider'])
            if self.transformed:
                self._filter_region=self._region_signature();self._filter_band=tuple(map(float,self.fft_slider.val))
            if self.has_phase:
                self.velo_slider.valmin,self.velo_slider.valmax=self.y_slider.val
                self.velo_slider_ax.set_xlim(*self.y_slider.val)
                self.velo_slider.set_val(sliders['velo_slider'])
                X,Y=np.meshgrid(np.linspace(*self.x_slider.val,self.phase.shape[1]+1),np.linspace(*self.y_slider.val,self.phase.shape[0]+1))
                self.phase_ax.pcolormesh(X,Y,self.phase,cmap='viridis')
                self.min_phase_lineout=self.phase_ax.plot(list(self.x_slider.val),[self.velo_slider.val[0]]*2,color='red')
                self.max_phase_lineout=self.phase_ax.plot(list(self.x_slider.val),[self.velo_slider.val[1]]*2,color='red')
                self.velo=self.velocity_lineout_ax.plot(np.linspace(*self.x_slider.val,self.phase.shape[1]),self.velocity)
        except Exception as exc:
            calibration_message(self,f'Cannot restore analysis progress: {exc}. Reopen after checking the snapshot.')

    def click_save(self, val):
        try:
            self.save_analysis_state()
            if self.has_phase:
                self._export_analysis()
            message = getattr(self, "_calibration_message", None)
            if message is not None:
                message.set_text("")
            self.fig.savefig(os.path.join(self.shot_folder, "analysis_preview.png"), dpi=160)
            calibration_message(self,'Analysis progress saved. Reopen Analysis to resume.' if self.has_phase else 'Draft saved. Any earlier velocity CSV remains unchanged.')
            return True
        except Exception as exc:
            calibration_message(self,f'Cannot save analysis progress: {exc}');return False

    def save_and_exit(self, event):
        if self.click_save(event):
            if hasattr(self,'return_to_group'):self.return_to_group()
            else:plt.close(self.fig)

    def _export_analysis(self):
        """
        procedure to execute when clicking save in the analysis plot
        """
        save = {}

        #save bounds (upper/lower for x and y and the reference lineout)
        save["x_bounds"] = [i for i in self.x_slider.val]
        save["y_bounds"] = [i for i in self.y_slider.val]
        save["ref_bounds"] = [i for i in self.ref_slider.val]

        #Save fft filter values
        save["fft_filter"] = [i for i in self.fft_slider.val]

        #save whether the phase has been normalized to the reference
        save["normalized"] = self.normalized

        #save the transformations that have been applied
        save["gauss_applied"] = self.gauss_applied
        save["median_applied"] = self.median_applied
        save["median_x"] = self.median_x
        save["median_y"] = self.median_y

        #save the vpf and whether it has been applied
        save["vpf"] = float(self.vpf_box.text)
        save["vpf_applied"] = self.vpf_applied

        #save the velocity lineout bounds
        save["velo_lineout_bounds"] = [i for i in self.velo_slider.val]

        #save whether the phase has been zeroed
        save["phase_zeroed"] = self.phase_zeroed

        #save the velocity lineout
        phase_time = np.linspace(self.x_slider.val[0], self.x_slider.val[1], self.phase.shape[1])
        velo_df = pd.DataFrame({"time": phase_time, "velo": self.velocity})
        velo_df.to_csv(f"{self.shot_folder}/velocity.csv")
        params_df = pd.DataFrame(save)
        params_df.to_csv(f"{self.shot_folder}/analysis_params.csv")


    def click_ref_norm(self, val):
        """
        normalize to reference
        """
        if not self.has_phase:
            calibration_message(self, "Get Phase before normalization."); return
        #get ref image
        self.ref_img = VISARImage(self.ref_info["fname"].values[0], sweep_speed = self.sweep_speed, slit_size = self.slit_size)

        #apply corrections
        self.ref_img.apply_correction(self.correction) #apply beam correction
        self.ref_img.shear_data(self.shear_angle) #apply shear from shot ref
        self.ref_img.align_time(self.time.time)

        #get reference phase
        self.ref_phase = self.ref_img.get_phase_igor(
            x_bounds=(self.x_slider.val[0],self.x_slider.val[1]),
            y_bounds=(self.y_slider.val[0], self.y_slider.val[1]),
            fband=(self.fft_slider.val[0], self.fft_slider.val[1]),
            angle_deg=0.0,          # or your shear/tilt if not already corrected upstream
            use_hann=True,
            vpf=1)

        #subtract reference phase from shot phase
        self.phase = self.phase - self.ref_phase

        #plot the new phase
        self.phase_ax.clear()
        self.phase_ax.set_title("Phase")
        X, Y = np.meshgrid(np.linspace(self.x_slider.val[0], self.x_slider.val[1], self.phase.shape[1] + 1), np.linspace(self.y_slider.val[0], self.y_slider.val[1], self.phase.shape[0] + 1))
        vmin = int((self.velo_slider.val[0] - self.y_slider.val[0])/self.img.space_per_pixel)
        vmax = int((self.velo_slider.val[1] - self.y_slider.val[0])/self.img.space_per_pixel)
        self.velocity = self.phase[vmin:vmax, :].mean(axis = 0)
        self.phase_ax.pcolormesh(X, Y, self.phase, cmap = "viridis")
        self.velo[0].set_ydata(self.velocity)
        self.min_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[0], self.velo_slider.val[0]], color = "red")
        self.max_phase_lineout = self.phase_ax.plot([self.x_slider.val[0], self.x_slider.val[1]], [self.velo_slider.val[1], self.velo_slider.val[1]], color = "red")
        self.fig.canvas.draw_idle()
        self.normalized = True
        self.vpf_applied = False

    def set_sliders(self):
        self.x_slider.on_changed(self.update_x_slider)
        self.y_slider.on_changed(self.update_y_slider)
        self.ref_slider.on_changed(self.update_ref_slider)
        self.fft_slider.on_changed(self.update_fourier_slider)
        self.velo_slider.on_changed(self.update_velo_slider)

    def set_buttons(self):
        self.fft_button.on_clicked(self.click_fft_button)
        self.filter_button.on_clicked(self.click_filter_button)
        self.get_phase_button.on_clicked(self.click_get_phase)
        self.gaussian_filter_button.on_clicked(self.click_gaussian_filter)
        self.median_filter_button.on_clicked(self.click_median_filter)
        self.zero_phase_button.on_clicked(self.click_zero_phase)
        self.vpf_button.on_clicked(self.click_vpf)
        self.ref_norm_button.on_clicked(self.click_ref_norm)
        self.save_exit_button.on_clicked(self.save_and_exit)
        self.view_filtered_button.on_clicked(self.view_filtered)

    def show_plot(self):
        self.initialize_plot()
        if self.showing_visar == False:
            self.show_visar()
        if self.showing_phase_region == False:
            self.show_phase_region()
        self.restore_analysis_state()
        self.set_sliders()
        self.set_buttons()
        self.fourier_lineout_ax.callbacks.connect("xlim_changed", self.fft_plot_zoom_update)
        plt.tight_layout()
        plt.show()
