# PVAT
Python VISAR Analysis Tool

# Overview  
Analyze VISAR in Python using experimental or synthetic data.

Follow the tutorial to:  
  - Set up the data and analysis directories
  - Generate synthetic data (optional)
  - Perform BeamRef, ShotRef, and Shot calibrations
  - Perform phase and velocity analysis
  - Save, search, and reopen previous analyses

Below the tutorial are examples for performing functions in python  
More python examples can be observed in test_VISAR.py
  
# Tutorial

## 1. Installation

Download or clone the PVAT repository and navigate to the repository directory in your terminal.
```
conda activate pvat
cd "C:\...\GitHub\PVAT"
```

Install the required libraries:
```
pip install -r requirements.txt
```

## 2. Organize JLF Data
```
python setup.py
```
When prompted, enter the path to the experimental data folder containing the JLF shot log and the VISAR1 and VISAR2 subfolders.

For example:

```
data/
    JLF 2025 shot log.xlsx
    VISAR1/
    VISAR2/
```

The setup script generates `real_info.csv` from the experimental metadata and creates the Analysis and SyntheticData directories within the selected data folder. The selected directory is saved locally in `data_dir.txt` and does not need to be entered again unless the data location changes.

## 3. Generate Synthetic Data (Optional)
```
python generate_synthetic_data.py
```
The synthetic TIFF images and metadata are saved in the SyntheticData subfolder of the selected data directory.

## 4. Run the GUI
```
python gui.py
```
Select **Start New Analysis** or **Open Saved Analysis**.

For subsequent sessions, only `python gui.py` is required, provided the Python environment and data directory have already been configured.

# Start New Analysis

1. Select Real Data or Synthetic Data
2. Enter a name for the analysis group
3. Select the corresponding BeamRef, ShotRef, and Shot images

All three images and their calibration versions are organized within the same analysis group. For experimental data, selecting the Shot or ShotRef first can help identify the VISAR channel and sweep time before selecting the BeamRef. Sweep times are obtained from the shot log when available, but confirm or select 20ns default when not available.

The recommended calibration order is:
```
BeamRef -> ShotRef -> Shot -> Analysis
```

## 1. BeamRef

- Adjust the heatmap threshold for visibility
- Adjust the beam and fiducial lineout bounds
- Select the number of chops
- Select **Auto Chop** or **Manual Chop** to determine the beam correction
- Inspect the fitted or manually selected beam centers
- Select **Apply Correction**
- Adjust Start Time and select **Center Time** as appropriate
- Select **Take Lineout**
- Select **Save Time Calibration**
- Select **Save & Exit**

## 2. ShotRef

- Select the corresponding ShotRef within the analysis group
- Adjust the heatmap threshold and fiducial bounds
- Select **Apply Beam Calibration**
- Select **Get Ref Lineout**
- Select **Add Shear** and adjust the shear angle
- Select **Shear** to apply the correction
- Adjust the time shift and select **Center Time** as appropriate
- Select **Save Time Calibration**
- Select **Save & Exit**

## 3. Shot

- Select the corresponding Shot within the analysis group
- Adjust the heatmap threshold and fiducial bounds
- Select **Apply Beam Calibration**
- Select **Get Ref Lineout**
- Select **Do Shear From Ref**
- Adjust the time shift and select **Center Time** as appropriate
- Specify and mark the breakout time and uncertainty, if applicable
- Select **Save Calibration**
- Select **Go to Analysis** to continue, or **Save & Exit** to return to the analysis group.

## 4. Analysis

- Adjust the x, y, and reference bounds
- Select **Get FFT**
- Adjust the Fourier filter bounds and select **Filter**
- Select **View Filtered** to inspect the filtered image
- Select **Get Phase**
- Apply Gaussian filtering, median filtering, reference normalization, or phase zeroing as appropriate
- Adjust the velocity lineout bounds
- Enter and apply the appropriate velocity-per-fringe (VPF)
- Select **Save & Exit**

Analysis progress, parameters, calculated arrays, velocity lineouts, and an analysis figure are saved within the corresponding Shot version folder

# Open Saved Analysis

Select **Open Saved Analysis** from the main menu

Search for existing analysis groups using any combination of:
- Real Data, Synthetic Data, or All
- Shot number
- VISAR channel

Use the Up and Down buttons to navigate through the available analysis groups

- Select an existing version to continue working on it
- Select **New Version** to create a separate calibration version
- Select **Analysis** beside a completed Shot to directly reopen its phase and velocity analysis

# Python Examples

## Align a Beam reference  
Use the below code to align the synthetically generated 20ns beam reference
```
from VISAR import RefImage
from InteractivePlots import BeamAligner

ref_file = "SyntheticData/20nsBeamReference.tif"
ref = RefImage(fname = ref_file, sweep_speed = 20, slit_size = 500)
aligner = BeamAligner(ref)
aligner.initialize_plot()
aligner.show_plot()
```

## Generate synthetic data  

```
from SyntheticData import SyntheticBeamCalibration
 
simulated = SyntheticBeamCalibration(sweep_speed = 20, slit_size = 500, time_points = 1000, space_points = 500)  
simulated.generate_background(500)  
simulated.generate_beam(3.5, 1, 200, max_loc = 450)  
synthetic_img = VISARImage(fname = None, data = simulated.data, sweep_speed = simulated.sweep_speed, slit_size = simulated.slit_size)  
fig = plt.subplots()  
ax = plt.subplot(1, 1, 1)  
ax.set_title("Simulated Image")  
synthetic_img.show_data(ax, minmax = (simulated.data.min(), simulated.data.max()))  
plt.show()  
```
