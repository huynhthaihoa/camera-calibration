# Camera Calibration Tool

## Introduction
To understand what "camera calibration" is, I recommend reading the following articles before going on to further steps:
- [MathWorks - What Is Camera Calibration?](https://www.mathworks.com/help/vision/ug/camera-calibration.html?lang=en)
- [Towards Data Science - What are Intrinsic and Extrinsic Camera Parameters in Computer Vision?](https://towardsdatascience.com/what-are-intrinsic-and-extrinsic-camera-parameters-in-computer-vision-7071b72fb8ec)

This library is for **camera calibration** (estimating camera intrinsic parameters, including the **camera matrix** and **distortion coefficients**) and **undistortion** (removing **distortion effects**). 

## Supported camera models
- Fisheye camera
- Pinhole camera (normal camera)
- Double Sphere camera model ([Usenko et al., 2018](https://github.com/VladyslavUsenko/basalt))

## Supported sensor types
- RGB sensor
- Thermal (infrared) sensor

# Library structure
The library includes 4 scripts:
- [calibration.py](calibration.py): script to **calibrate** the camera/video file
- [undistortion.py](undistortion.py): script to **undistort** the camera/video file
- [calibration_images.py](calibration_images.py): script to **calibrate** the images (all images must be captured by the same camera)
- [undistortion_images.py](undistortion_images.py): script to **undistort** the images

Testing with synthetic data:
- [synth_chessboard.py](synth_chessboard.py): script to **generate** chessboard images from a known camera (pinhole, fisheye, or double sphere), with the ground truth saved next to them
- [verify_synthetic.py](verify_synthetic.py): script to **calibrate** those images and compare the result with the known camera

Utilities:
- [utils.py](utils.py): Calibrator class and other utility functions
- [Checkerboard-A3-55mm-6x4.pdf](Checkerboard-A3-55mm-6x4.pdf): checkerboard pattern file for calibrating the camera
- [pyproject.toml](pyproject.toml): uv project file for installing dependencies

# Installation
- Install [uv](https://docs.astral.sh/uv/), then sync dependencies:
```uv sync```
- Run any script with `uv run`, e.g.:
```uv run python calibration.py -i 0 -m 0 -l -c "10,7" -o "C:\Users\hoa\Pictures\Camera Roll\calibration.xml" -g good -d detect```

# Usage

## 1. Calibration
### Disclaimer
For pinhole/fisheye camera models, the distortion coefficient values are in the format k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4[, tx, ty]]]]) of 4, 5, 8, 12, or 14 elements:
- k[] values are the **radial coefficients**.
- p[] values are the **tangential distortion coefficients**.
- s[] values are the **thin prism distortion coefficients**.
- Higher-order coefficients are currently not considered.

For the double-sphere camera model, the distortion coefficients are `[xi, alpha]` (2 elements), and the camera matrix `K` contains `fx, fy, cx, cy` as usual.

### 1.1. Calibration using stream data (video/USB stream)

1. Print the checkerboard and attach it to a rigid, flat surface (you can use the [existing file](Checkerboard-A3-55mm-6x4.pdf) or download from [here](https://markhedleyjones.com/projects/calibration-checkerboard-collection)). Make sure that there is a thick white border all around the checkerboard pattern. This white border is needed to facilitate corner detection.

2. Run the script **calibration.py** with the below command:

```
python calibration.py -i [index] -m [model] -t [thermal] -l [low_res] -c [checkerboard_size] -p [param_thres] -q [quantity_thres] -o [output_path] -g [good] -d [detect]
```

where:

- **index**: input source (camera index/video path). The default value is `0`.
 <!-- - **fisheye**: if set, the camera is supposed to be a **fisheye model** (if it is supposed to be a **pinhole model**, one can skip it)
 - **double_sphere**: if set, the camera is supposed to follow the **double sphere camera model** (mutually exclusive with `-f`) -->
 - **model**: select the camera model (0: pinhole, 1: fisheye, 2: double sphere) (default is 0) 
 - **thermal**: if set, the camera sensor is supposed to be a **thermal sensor** (if it is supposed to be an **RGB sensor**, one can skip it)
 - **low_res**: flag to set if the camera/video has a low resolution. The default value is `False` (if the camera/video has a low resolution, add the flag `-l` to the command; otherwise, skip it). If the camera/video has a high resolution, it is highly recommended to skip this flag to achieve better checkerboard detection => better calibration.
 - **checkerboard_size**: checkerboard size (the number of corners per row x the number of corners per column). The default value is `6, 4`.
 - **param_thres**: The parameter threshold for evaluating the detected corners is **good** and will be used for calibration. The default value is `0.2`.
 - **quantity_thres**: the minimum number of images with **good** detected corners that will be considered enough for calibration. The default value is `40` (images).
 - **output_path**: output calibration file path (XML file). The default path is `output.xml`.
 - **good**: directory to save **good** images (images that have a **good** detected corner). Leave it empty if you don't want to save.
 - **detect**: directory to save **detected** images (good corner detection result). Leave it empty if you don't want to save.
 
example:
```
python calibration.py -i 0 -m 0 -l -c "10,7" -o "C:\Users\hoa\Pictures\Camera Roll\calibration.xml" -g good -d detect
```

3. Move the camera to capture the checkerboard image in different viewpoints. Try to cover all the visible areas of the camera and make sure that **every corner of the checkerboard is visible** from the camera's viewpoint. On each viewpoint where checkerboard corners are detected, these corners will be displayed:
```
 - If the script didn't detect corners in the current image, a message "Detect corners failed. Accumulated [number of collected images] images!" will be displayed
  
 - If the script detected corners in the current image, but the detected corners aren't "good" enough to be used for the calibration, a message "Detect bad corners. Accumulated [number of collected images] images!" will be displayed

 - If the script detects corners in the current image and the detected corners are "good" so that the image can be used for the calibration, a message "Detect good corners. Accumulated [number of collected images] images!" will be displayed
    
 - If there are enough valid images for calibration, a message "Enough images for calibration!" will be displayed
```

To calibrate the thermal (infrared) camera, the checkerboard should be placed on a hot surface (for example, under sunlight or halogen light) to enhance the contrast between "black" and "white" squares, which is essential for the checkerboard detection algorithm. 

4. When the script has already collected enough valid images for calibration, press the button `Q` on the keyboard to finish inspecting images, or it will automatically finish if the input is a video and all frames have been inspected.
5. The calibration information will be displayed on the terminal, including:
    - Number of "valid" images from the input stream that are used for calibration
    - **DIM**: input resolution
    - **K**: camera matrix
    - **D**: distortion coefficients
    - **rvecs**: rotation matrices estimated from each of the "valid" images
    - **tvecs**: translation vectors estimated from each of the "valid" images
    - **reproj_err**: reprojection error to judge the calibration performance; we aim
 to minimize this value as much as possible

### 1.2. Calibration using captured images

1. Run the script **calibration_images.py** with the below command:

```
python calibration_images.py -i [input] -m [model] -t [thermal] -l [low_res] -c [checkerboard_size] -p [param_thres] -q [quantity_thres] -o [output_path] -g [good] -d [detect]
```

where:

- **input**: the directory which contains captured images.
 <!-- - **fisheye**: if set, the camera is supposed to be a **fisheye model** (if it is supposed to be a **pinhole model**, one can skip it)
 - **double_sphere**: if set, the camera is supposed to follow the **double sphere camera model** (mutually exclusive with `-f`) -->
 - **model**: select the camera model (0: pinhole, 1: fisheye, 2: double sphere) (default is 0)  
 - **thermal**: if set, the camera sensor is supposed to be a **thermal sensor** (if it is supposed to be an **RGB sensor**, one can skip it)
 - **low_res**: flag to set if the camera/video has a low resolution. The default value is `False` (if the camera/video has a low resolution, add the flag `-l` to the command; otherwise, just skip it). If the camera/video has a high resolution, it is highly recommended to skip this flag to achieve better checkerboard detection => better calibration results.
 - **checkerboard_size**: checkerboard size (the number of corners per row x the number of corners per column). The default value is `6, 4`.
 - **param_thres**: The parameter threshold for evaluating the detected corners is **good** and will be used for calibration. The default value is `0.2`.
 - **quantity_thres**: the minimum number of images with **good** detected corners that will be considered enough for calibration. The default value is `40` (images).
 - **output_path**: output calibration file path (XML file). The default path is `output.xml`.
 - **good**: directory to save **good** images (images that have a **good** detected corner). Leave it empty if you don't want to save.
 - **detect**: directory to save **detected** images (good corner detection result). Leave it empty if you don't want to save.
 
example:
```
python calibration_images.py -i input -m 0 -l -c "10,7" -o "C:\Users\hoa\Pictures\Camera Roll\calibration.xml" -g good -d detect
```

3. On each image where checkerboard corners are detected, these corners will be displayed:
```
 - If the script didn't detect corners in the current image, a message "Detect corners failed. Accumulated [number of collected images] images!" will be displayed
  
 - If the script detected corners in the current image, but the detected corners aren't "good" enough to be used for the calibration, a message "Detect bad corners. Accumulated [number of collected images] images!" will be displayed

 - If the script detects corners in the current image and the detected corners are "good" so that the image can be used for the calibration, a message "Detect good corners. Accumulated [number of collected images] images!" will be displayed
    
 - If there are enough valid images for calibration, a message "Enough images for calibration!" will be displayed
```

To calibrate the thermal (infrared) camera, the checkerboard must be placed on the hot surface. 

4. When the script has already collected enough valid images for calibration, press the button `Q` on the keyboard to finish inspecting images, or it will automatically finish if all images have been inspected.
5. The calibration information will be displayed on the terminal.

## 2. Undistortion

### Disclaimer 
Currently, the library cannot fully undistort the fisheye image with an angle of view >= 180: the region around the image border will be cropped out even if you set the zoom value to 1.

### 2.1. Undistortion on stream data (video/USB stream)
1. Run the script **undistortion.py** with the below command:

```
python undistortion.py -i [index] -c [calibration_path] -s [show_original] -z [zoom]
```
where:
- **index**: input source (camera index/video path). The default value is 0.
- **calibration_path**: calibration file path (XML file).
- **show_original**: show original video or not (if you don't want to show the original video, skip this param)
- **zoom**: Zoom value, ranges from `0` (zoomed in, all pixels in the calibrated image are valid) to `1` (zoomed out, all pixels in the original image are in the calibrated image). The default value is `0`.
 <!-- - **camera_model**: camera model (0: pinhole, 1: fisheye). The default value is 0 (pinhole camera). -->

example:
```
python undistortion.py -i 0 -c "C:\Users\hoa\Pictures\Camera Roll\calibration.xml" -s -z 1.0
```
2. Press the button `Q` on the keyboard to exit the stream, or it will automatically finish if the input is a video and all frames have been inspected.
### 2.2. Undistortion on images
1. Run the script **undistortion_images.py** with the below command:

```
python undistortion_images.py -i [input] -o [output] -c [calibration_path] -s [show_original] -z [zoom]
```
where:
- **input**: input images directory.
- **output**: directory to save undistortion result image.
- **calibration_path**: calibration file path (XML file).
- **show_original**: show the original image or not (if you don't want to show the original image, skip this param)
- **zoom**: Zoom value, ranges from `0` (zoomed in, all pixels in the calibrated image are valid) to `1` (zoomed out, all pixels in the original image are in the calibrated image). The default value is `0`.
 <!-- - **camera_model**: camera model (`0`: pinhole, `1`: fisheye). The default value is `0` (pinhole camera). -->

example:
```
python undistortion_images.py -i "input" -o "output" -c "C:\Users\hoa\Pictures\Camera Roll\calibration.xml" -s -z 1.0
```
2. Press the button `Q` on the keyboard to finish inspecting images, or it will automatically finish if all images have been inspected.

## 3. Synthetic chessboard images (verifying a calibration)

Real photos never tell you the true camera, so you cannot see how far a calibration is from the truth. These two scripts make images from a camera you choose, then check how well the calibration recovers it. Use them to test the calibration pipeline or to see how blur, noise, or board placement affects the results.

Both scripts support the three camera models of this repo, with the same numbering as `-m` in the other scripts:

| `--model` | Camera model | Parameters | Calibrated in `verify_synthetic.py` with |
| --- | --- | --- | --- |
| 0 (default) | pinhole + OpenCV distortion | `k1 k2 p1 p2 k3` | `cv2.calibrateCamera` |
| 1 | fisheye (OpenCV `cv2.fisheye`) | `k1 k2 k3 k4` | `cv2.fisheye.calibrate` (see the note in 3.3) |
| 2 | double sphere ([Usenko et al., 2018](https://github.com/VladyslavUsenko/basalt)) | $`\xi`$, $`\alpha`$ | `utils.DoubleSphereModel.calibrate` |

The fisheye model maps the angle $`\theta`$ between a ray and the optical axis to the distorted angle $`\theta_d = \theta\,(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)`$, which sets the pixel's distance from the principal point. The double-sphere model projects a point onto two unit spheres whose centers are $`\xi`$ apart, then onto a pinhole camera shifted by $`\alpha/(1-\alpha)`$. Both models can see rays at more than 90° from the optical axis.

### 3.1. How the images are made

For every pixel, `synth_chessboard.py` works backward from the image to the board:

1. **Pixel to ray.** Each pixel is split into `ss × ss` sub-samples (default 4 × 4). Each sub-sample is mapped back to the direction of the ray that lands there, by the inverse of the camera model:
   - pinhole: $`K^{-1}`$, then the inverse of the distortion model, solved by iteration with `cv2.undistortPoints`;
   - fisheye: $`K^{-1}`$, then Newton's method on $`\theta_d(\theta)`$;
   - double sphere: the closed-form inverse from the paper.

 Every ray is projected back and kept only if it lands on its own sub-sample (to within 0.001 px). Pixel centers sit at integer coordinates, as in OpenCV. The rays depend only on the camera, so they are computed once and reused for all views.
2. **Ray to board.** For each view, every ray is intersected with the board plane ($`Z = 0`$ in board coordinates), and the hit point is colored black or white by its square. Points beyond the squares get a white border, and everything else is a gray background.
3. **Average.** The sub-samples of each pixel are averaged, so square edges are smooth (anti-aliased), like in a real photo.
4. **Optional effects** (all off by default), applied in this order:
   - **lighting gradient** (`--light-gradient`): in step 2, the brightness of every board point falls linearly from one side of the board to the other, in a random direction per view. The gradient is fixed to the board, so it moves with it; the background is not affected.
   - **shadow** (`--shadow`, `--shadow-soft`): also in step 2, a straight shadow edge crosses the board through a random point of the corner grid, at a random angle per view. The shadowed side is darker by the fraction `--shadow`, and the edge goes from light to shadow over `--shadow-soft` meters (0 = a hard edge).
   - **glare** (`--glare`, `--glare-radius`): also in step 2, a bright spot centered on a random point of the corner grid adds $`G\,e^{-(d/R)^2}`$ gray levels, where $`d`$ is the distance on the board from the spot's center, $`G`$ is `--glare` and $`R`$ is `--glare-radius`.
   - **motion blur** (`--motion`): camera shake during the exposure. The camera turns by `--motion` degrees about a random axis per view, at a steady speed. Steps 2 and 3 run for several camera rotations, evenly spaced over the exposure, and the images are averaged. By default, the number of renders is chosen so that no corner moves more than 0.5 px between two of them (`--motion-steps` sets it by hand). The true corners are those of the mid-exposure pose, and every corner stays valid and inside `--margin` for the whole exposure.
   - **vignetting** (`--vignette`): the whole image is multiplied by $`1 - V r^2`$, where $`r`$ is the distance from the image center divided by the distance to an image corner. So the brightness falls by the fraction $`V`$ at the corners.
   - **blur, exposure and noise** (`--blur`, `--exposure`, `--noise`): Gaussian blur, then the image is multiplied by `--exposure`, then Gaussian noise is added. Every value is clipped to 0–255 when the image is saved, so bright areas (white squares, glare) can overexpose and lose all detail.

 The effects use their own random numbers, so turning one on does not change the board poses or the directions of the other effects. None of them changes the geometry, so the true corners stay the same.

Some pixels have no ray because they lie outside the range over which the model can be inverted (see 3.4). They are painted gray (128) for the pinhole model and black (0) for the fisheye and double-sphere models, like the dark area around a real fisheye image.

Each view gets a random board pose: a tilt between 15° and 45° about a random axis in the board plane, a spin of up to ±30° in the plane, and a random position and depth. A pose is kept only if
- every corner is at least `--margin` px inside the image,
- neighboring corners are at least `--min-spacing` px apart (see 3.4), and
- every corner is in front of the camera ($`z > 0`$) and inside the model's valid range:
  - pinhole: the distortion model is still increasing (see 3.4);
  - fisheye: $`\theta`$ stays below 95 % of the angle where $`\theta_d`$ stops increasing, and $`\theta_d`$ stays below 88° (see 3.4);
  - double sphere: the point is inside the model's projection range.

With `--coverage`, the views are spread over the whole image instead. View $`i`$ goes to cell $`i \bmod 9`$ of a 3 × 3 grid over the image: the four corner cells first, then the four edge cells, then the center. In an edge or center cell, the board center is aimed at a random pixel of that cell. In a corner cell, the board is anchored instead: its outer corner that points toward the image corner is placed on the ray through a random pixel up to 100 px inside the margin, and the board is turned to face that ray. If no pose passes the checks, the target pixel is moved toward the image center in steps of 2 % (the "target scale" the script prints); if that also fails, the view falls back to the cell, then to the default sampler, with a warning. The checks above stay the same.

The true corner positions come from each model's own projection code: `cv2.projectPoints` for pinhole, `cv2.fisheye.projectPoints` for fisheye, and `utils.DoubleSphereModel.projectPoints` for double sphere. So they follow the same model as the calibration.

### 3.2. Generate the images

```
uv run --frozen python synth_chessboard.py --out synthetic_data
uv run --frozen python synth_chessboard.py --model 1 --out synthetic_data_fisheye
uv run --frozen python synth_chessboard.py --model 2 --out synthetic_data_ds
```

Each command writes `view_00.png` … `view_14.png` and `ground_truth.json` to its output folder. This takes about 40 s for pinhole, 11 s for fisheye, and 8 s for double sphere. Folders named `synthetic_data*` are git-ignored. The same `--seed` always gives the same images.

Default camera for each model:

| Parameter | Pinhole (`--model 0`) | Fisheye (`--model 1`) | Double sphere (`--model 2`) | Flag |
| --- | --- | --- | --- | --- |
| Image size | 1920 × 1080 | 1280 × 960 | 1280 × 960 | `--width`, `--height` |
| Focal length in pixel heights, $`f`$ (OpenCV `fy`) | 1150 | 350 | 350 | `--f` |
| Pixel aspect ratio, $`a = f_x / f_y`$ | 1.0435 (so `fx` ≈ 1200) | 1.0 | 1.0 | `--a` |
| Principal point $`(u_0, v_0)`$ | (960, 540) | (640, 480) | (640, 480) | `--u0`, `--v0` |
| Distortion | `k1 k2 p1 p2 k3` = `-0.2 0 0 0 0` | `k1 k2 k3 k4` = `0.05 -0.01 0.002 -0.0005` | $`\xi = -0.2`$, $`\alpha = 0.6`$ | `--dist` (5 values), `--fisheye-k` (4 values), `--xi`, `--alpha` |
| Board-center depth, meters | 0.35 – 0.8 | 0.12 – 0.3 | 0.12 – 0.3 | `--distance MIN MAX` |
| Skew | none ($`\theta = 90^\circ`$) | none | none | — |

The pinhole camera is the one used in the 3D-vision note on the camera matrix. The fisheye and double-sphere camera values are made-up examples, not measured from a real lens. With them, the fisheye camera sees up to 122° from the optical axis, and the double-sphere camera up to about 122° at the image corners. Each model uses only its own distortion flags: for example, `--dist` has no effect with `--model 1`.

Other flags (the same for every model):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | 0 | camera model: 0 pinhole, 1 fisheye, 2 double sphere |
| `--out` | `synthetic_data` | output folder |
| `--cols`, `--rows` | 9, 6 | inner corners per row and per column (the board has 10 × 7 squares) |
| `--square` | 0.025 | square side, meters |
| `--views` | 15 | number of images |
| `--tilt MIN MAX` | 15 45 | board tilt range, degrees |
| `--margin` | 30 | min distance from every corner to the image border, px |
| `--min-spacing` | 24 | min distance between neighboring corners in the image, px |
| `--ss` | 4 | sub-samples per pixel side (anti-aliasing) |
| `--blur` | 0 | Gaussian blur sigma, px (0 = off) |
| `--noise` | 0 | Gaussian noise sigma, gray levels (0 = off) |
| `--light-gradient` | 0 | fraction (0–1) by which board brightness falls across the board (0 = off) |
| `--vignette` | 0 | fraction (0–1) by which brightness falls at the image corners (0 = off) |
| `--shadow` | 0 | fraction (0–1) by which the shadowed side of a shadow edge is darker (0 = off) |
| `--shadow-soft` | 0.002 | width of the shadow edge's transition, meters (0 = hard edge) |
| `--glare` | 0 | gray levels added at the center of a glare spot (0 = off) |
| `--glare-radius` | 0.03 | glare radius, meters (the added brightness falls to $`1/e`$ there) |
| `--exposure` | 1 | brightness gain after blur; above 1, bright areas clip at 255 |
| `--motion` | 0 | camera rotation during the exposure, degrees (0 = off) |
| `--motion-steps` | 0 | renders averaged per view for `--motion` (0 = automatic) |
| `--coverage` | off | spread the views over the whole image, image corners included (see 3.1) |
| `--seed` | 0 | random seed for poses, noise and effect directions |

Examples:
```
# blur and noise, closer to real photos
uv run --frozen python synth_chessboard.py --out synthetic_data_noisy --blur 0.8 --noise 2 --seed 1

# another pinhole camera: stronger barrel distortion, square pixels, 25 views
uv run --frozen python synth_chessboard.py --out synthetic_data_wide --f 900 --a 1.0 --dist -0.3 0.08 0 0 0 --views 25

# fisheye camera with blur and noise
uv run --frozen python synth_chessboard.py --model 1 --out synthetic_data_fisheye_noisy --blur 0.8 --noise 2 --seed 1

# uneven lighting (board gradient and vignetting) with noise, about 1 min
uv run --frozen python synth_chessboard.py --out synthetic_data_light --light-gradient 0.6 --vignette 0.5 --noise 2

# fisheye camera shaken by 1 degree during each exposure, about 2 min
uv run --frozen python synth_chessboard.py --model 1 --out synthetic_data_fisheye_motion --motion 1

# fisheye camera with a shadow edge across the board (half as bright on the shadowed side)
uv run --frozen python synth_chessboard.py --model 1 --out synthetic_data_fisheye_shadow --shadow 0.5

# double-sphere camera with views spread over the whole image, image corners included
uv run --frozen python synth_chessboard.py --model 2 --out synthetic_data_ds_coverage --coverage
```

`--motion` renders each view many times, so it is slow: the script prints the smear and the number of renders for each view. With `--motion 1`, the default pinhole camera needs 34–46 renders per view (smear 16–22 px, about 8.5 min for 15 views), and the fisheye camera 11–18 (smear 5–8 px).

`ground_truth.json` holds:
- the camera: `model` (`pinhole`, `fisheye` or `double_sphere`), `K`, `dist`, `f`, `a`, `image_size`. `dist` holds the model's own parameters: `[k1, k2, p1, p2, k3]`, `[k1, k2, k3, k4]` or `[xi, alpha]`. The fisheye model also records `theta_max_deg`, the angle where $`\theta_d`$ stops increasing.
- the board: `cols`, `rows`, `square`;
- the settings: `blur`, `noise`, `light_gradient`, `vignette`, `motion_deg`, `shadow`, `shadow_soft`, `glare`, `glare_radius`, `exposure`, `coverage`, `seed`, `supersampling`;
- for each view: the file name, `rvec`, `tvec` (board to camera, as in OpenCV; mid-exposure with `--motion`), `tilt_deg`, and the true pixel position of every corner in OpenCV's order. With `--light-gradient`, also `light_angle_deg`, the direction in which the board gets darker. With `--motion`, also `motion_axis` (camera frame), `motion_steps`, and `motion_smear_px`, the longest path of a corner during the exposure. With `--shadow`, also `shadow_angle_deg` and `shadow_point` (a board point on the shadow line, meters); with `--glare`, also `glare_center` (board coordinates, meters). With `--coverage`, also `cell` (column and row in the 3 × 3 grid) and, for anchored views, `anchor_scale`.

### 3.3. Calibrate and compare

```
uv run --frozen python verify_synthetic.py --data synthetic_data
uv run --frozen python verify_synthetic.py --data synthetic_data_fisheye
uv run --frozen python verify_synthetic.py --data synthetic_data_ds
```

The script reads the camera model from `ground_truth.json`, then
1. detects the corners in every image with `cv2.findChessboardCorners`, or, where that fails, with `cv2.findChessboardCornersSB` (flag `CALIB_CB_EXHAUSTIVE`), as the repo's scripts do, and refines them with `cv2.cornerSubPix` (window `(11, 11)`). It prints a line for every board found only by `findChessboardCornersSB` and for every board not found, and the count of the former in the summary line,
2. prints how far the detected corners are from the true ones. This checks the corner detector before any calibration,
3. calibrates with the solver for that model and prints true vs estimated values:
   - pinhole: `cv2.calibrateCamera` with its default model (five distortion coefficients, no skew);
   - fisheye: `cv2.fisheye.calibrate` with the repo's flags (`utils.FISHEYE_CALIBRATION_FLAGS`: recompute extrinsics, no skew) from **a grid of 11 starting focal lengths**, keeping the result with the lowest RMS (`utils.fisheye_calibrate`, the same as the repo's scripts). It prints which start won. See the note below;
   - double sphere: `utils.DoubleSphereModel.calibrate`, the repo's own least-squares solver.

> **Note: the fisheye calibration runs from a grid of starts, in two stages.**
> `utils.fisheye_calibrate` runs `cv2.fisheye.calibrate` (with `cv2.CALIB_USE_INTRINSIC_GUESS`) from 11 starting focal lengths, $`f_0 = \max(w, h)/\pi \cdot 2^{k/4}`$ for $`k = -4, \dots, 6`$ (204–1152 px for 1280 × 960), each with the image center and zero distortion, and keeps the result with the lowest RMS error. From each start, it runs two stages: first with $`k_1 \dots k_4`$ fixed at zero (only the focal length, the center, and the board poses move), then with every parameter free, starting from the first stage's result. For $`k = 0`$, $`f_0`$ is the focal length of an equidistant lens that sees 180° across the larger image side. No start uses ground truth. The repo's scripts (`calibration.py` and `calibration_images.py` with `-m 1`, through `utils.Calibrator`) and `verify_synthetic.py` use the same function; `verify_synthetic.py` prints the start that won.
>
> Why: `cv2.fisheye.calibrate` reaches the true camera only from a limited range of starts, even with exact corners. Measured on 15 views per lens (`--f` sets with the default distortion, detected corners), as the starts $`f_0`$ that converge:
>
> | True f (px) | One stage | Two stages | Two stages, as a multiple of the true f |
> | --- | --- | --- | --- |
> | 200 | 171–343 | 171–685 | 0.86–3.4 |
> | 250 | 242–343 | 242–815 | 0.97–3.3 |
> | 350 (default) | 288–484 | 288–969 | 0.82–2.8 |
> | 600 | 407–815 | 407–1630 | 0.68–2.7 or more |
> | 800 | 484–1152 | 484–1630 | 0.6–2.0 or more |
> | 1000 | 407–1370 | 407–1630 | 0.41–1.6 or more |
>
> (1630 px was the highest start tested.)
>
> - **A start too high** breaks the distortion terms. The first steps have to shrink the focal length a lot, and part of that correction goes into $`k_1 \dots k_4`$; the next step overshoots the higher-order terms, and $`\theta_d(\theta)`$ stops increasing inside the image. Corners beyond that point cannot be undistorted, and `cv2.fisheye.calibrate` rebuilds every view's pose from undistorted corners at each iteration, so exactly the views with such corners get broken poses, and the solver stays stuck. For example, `--f 250` from $`f_0 = 407`$ px with exact corners: after two iterations, f is 265 px, but $`\theta_d(\theta)`$ turns over 281 px from the center; the 6 views with a corner beyond 281 px have view RMS errors of 76–180 px (one board 1600 km away), the other 9 are fine. The same happened in every too-high failure we traced (true f 250, 350, 600 and 800 px). Holding $`k_1 \dots k_4`$ at zero in the first stage avoids this, which is why the two stages widen the range upward.
> - **A start too low** likely fails because undistortion with the too-small $`f_0`$ pushes outer corners past the 90° cap of `cv2.fisheye.undistortPoints` (see 3.4): for the `--f 250` set, $`f_0 = 204`$ px maps the widest corner to 91.2°. The two stages do not change this limit.
>
> These ranges are measured, not derived. Neighboring grid starts are $`2^{1/4} = 1.19`$ times apart, so each tested lens has several starts inside its range.
>
> Without a guess, OpenCV's own start behaves like $`f_0 = \max(w, h)/2`$ (640 px here; passing 640 px as a guess gives the same result), found by experiment, not read from the OpenCV source. It misses the range of the default camera: on OpenCV 5.0 it stops with `Assertion failed: fabs(norm_u1) > 0 in function 'InitExtrinsics'`, on OpenCV 4.14 it ends with an RMS error of about 220 px. That was the repo's old code. A single fixed start fails too: $`f_0 = \max(w, h)/\pi`$ = 407 px misses both the 250 px and the 800 px lens.
>
> Results with the grid and two stages (`verify_synthetic.py`, 15 views each): f errors of 0.07, 0.01, 0.05, −0.05, 0.11, 0.05 and 0.01 px for true f = 200, 250, 350, 450, 600, 800 and 1000 px, all with an RMS of about 0.05 px; the noisy, motion, shadow and `--coverage` fisheye sets give the same results as before; the two stages leave every result table unchanged and only change which start wins. The repo's `calibration_images.py -m 1 -q 5` on 15 views each, old code → grid:
>
> | Lens | OpenCV's own start (old code) | Grid of starts, two stages |
> | --- | --- | --- |
> | default (350 px) | stops with the assertion | 350.10, `reproj_err` 0.048 |
> | default with `--coverage` (350 px) | wrong, `reproj_err` 309 | 349.95, 0.047 |
> | `--f 250` | wrong, `reproj_err` 476 | 250.11, 0.051 |
> | `--f 450`, `--f 600`, noisy default | correct | same result |
> | `--f 800` | 800.11, 0.046 | same result |
>
> The 11 starts, two stages each, take about 1 s on 15 views. A lens whose range lies outside 204–1152 px, or that has a much narrower range, can still fail; only 200–1000 px was tested.

Output for the default images:
```
camera model: pinhole
corner detection vs truth over 15 views: mean 0.0474 px, max 0.1692 px

quantity              true    estimate       error
f (= fy)         1150.0000   1149.7996     -0.2004
a (= fx / fy)       1.0435      1.0435      0.0000
u0                960.0000    960.0510      0.0510
v0                540.0000    540.4055      0.4055
k1                 -0.2000     -0.2000      0.0000
k2                  0.0000     -0.0001     -0.0001
p1                  0.0000      0.0000      0.0000
p2                  0.0000      0.0000      0.0000
k3                  0.0000      0.0001      0.0001
RMS error                       0.0509  px
```
```
camera model: fisheye
corner detection vs truth over 15 views: mean 0.0520 px, max 0.2565 px
fisheye calibration: lowest RMS from the start f0 = 969.1 px

quantity              true    estimate       error
f (= fy)          350.0000    350.0518      0.0518
a (= fx / fy)       1.0000      1.0000     -0.0000
u0                640.0000    639.9469     -0.0531
v0                480.0000    479.9543     -0.0457
k1                  0.0500      0.0498     -0.0002
k2                 -0.0100     -0.0097      0.0003
k3                  0.0020      0.0019     -0.0001
k4                 -0.0005     -0.0005     -0.0000
RMS error                       0.0519  px
```
```
camera model: double_sphere
corner detection vs truth over 15 views: mean 0.0494 px, max 0.1734 px

quantity              true    estimate       error
f (= fy)          350.0000    350.2758      0.2758
a (= fx / fy)       1.0000      1.0000     -0.0000
u0                640.0000    640.0232      0.0232
v0                480.0000    480.0347      0.0347
xi                 -0.2000     -0.1996      0.0004
alpha               0.6000      0.6002      0.0002
RMS error                       0.0482  px
```

How to read it:
- **Corner error.** On clean images, about 0.05 px is the corner detector's own error: the rendering itself is exact. A large value (≥ 1 px) means that some corners were detected poorly, and the calibration will be off as well.
- **RMS error.** This is the reprojection error of the fitted model on the same images: the root mean square distance per corner, in px, for every model (the value `cv2.calibrateCamera` returns). It stays small even if the estimate is wrong, so judge the result by the `error` column, which only synthetic data can give you. If some views have an RMS above 1 px, the script lists them after the RMS line, with the RMS of the other views. Such a view has wrong corners (strong glare, long motion smear) or a board pose that the solver got wrong, and a single one can make the total RMS large.
- **Zero coefficients.** Small nonzero values for `k2`, `p1`, `p2`, `k3` are normal: the fit uses them to absorb corner noise.

### 3.4. Limits and pitfalls

- **Fisheye calibration needs a good start.** See the note in 3.3: the grid of starts covers lenses from 200 to 1000 px here. Even from a good start, `cv2.fisheye.calibrate` can stop with the `InitExtrinsics` assertion for some sets of views, on OpenCV 4.14 and 5.0 alike. If that happens, try another `--seed` or more `--views`.
- **Small squares break corner refinement.** `cornerSubPix` with window `(11, 11)` looks at a 23 × 23 px area. If neighboring corners are closer than that, it mixes them up, and the error can reach several pixels. `--min-spacing` (default 24 px) rejects such views. Keep it above the full window width if you change the window. The same rule holds for real photos: keep the board close enough.
- **Each model has a limited range.** Pixels outside it have no ray and are painted as described in 3.1; the script prints their share. Board corners are always kept inside the valid range.
  - Pinhole: with $`k_1 < 0`$ and small $`k_2`$, $`k_3`$, the radial model $`r\,(1 + k_1 r^2 + k_2 r^4 + k_3 r^6)`$ stops increasing at some radius. With the default camera, this leaves about 1.5 % of the sub-samples without a ray, all near the image corners.
  - Fisheye: $`\theta_d(\theta)`$ stops increasing at `theta_max_deg` (122.7° for the default coefficients); 1.2 % of the sub-samples, at the image corners, lie beyond it.
  - Double sphere: the model projects only points with $`z > -w_2 \lVert p \rVert`$, where $`w_2`$ depends on $`\xi`$ and $`\alpha`$; 0.1 % of the sub-samples lie outside it.
- **Boards stay in front of the camera.** Fisheye and double-sphere images can show rays beyond 90°. Still, board corners are always kept at $`z > 0`$. `cv2.fisheye` computes $`\theta = \arctan(r)`$, which only holds for $`z > 0`$, and `utils.DoubleSphereModel.calibrate` starts from a pinhole pose estimate (`cv2.solvePnP`).
- **Double-sphere RMS in the repo's scripts.** `utils.DoubleSphereModel.calibrate` returns the RMS over x and y residuals separately, which is $`\sqrt{2}`$ times smaller than the RMS per corner. `verify_synthetic.py` instead prints the RMS per corner, so the three models can be compared. The `reproj_err` from `calibration_images.py -m 2` is the smaller of the two values.
- **The repo's scripts need more views.** `calibration_images.py` rejects some views by its own checks in `utils.py` (a border check, and a check that each view differs enough from the views already accepted), and by default it needs 40 accepted views. On the 15 default images of each model, it accepts all 15, which is still below 40, so lower `-q` to try it, for example:
  `uv run --frozen python calibration_images.py -i synthetic_data_ds -c "9,6" -m 2 -q 5 -o synthetic_data_ds/calibration.xml -g synthetic_data_ds/good -d synthetic_data_ds/detect`
- **By default, boards mostly land in the middle part of the image.** The default sampler does not push boards into the image corners, where distortion is largest; `--coverage` does (see 3.1). Measured on 15 views per model, default → `--coverage`:

 | Model | Image area under the boards | Nearest corner to each image corner | Corners within the outer fifth of each image corner |
 | --- | --- | --- | --- |
 | Pinhole | 42 % → 45 % | 240–498 → 122–134 px | 22 → 154 |
 | Fisheye | 37 % → 53 % | 309–397 → 265–266 px | 0 → 14 |
 | Double sphere | 47 % → 72 % | 258–406 → 143–155 px | 5 → 53 |

  - **Fisheye and double sphere can't reach the image corners.** Board corners are kept in front of the camera (as in the previous item). For the default fisheye camera, a ray at 90° lands about 590 px from the image center, while the image corners are 800 px away so that no corner can get closer than about 210 px to the center. The fisheye limit below, $ \theta_d < 88^\circ$, keeps corners at about 265 px. With the default double-sphere camera, corners got no closer than 143 px to the image corners in our test.
  - **Calibration on the `--coverage` sets.** `verify_synthetic.py` gives:
    - pinhole: f error 0.08 px (−0.20 px on the default set);
    - fisheye: f error −0.02 px, RMS 0.051 px.
    - double sphere: f error −0.31 px, $`\xi`$ −0.2007, $`\alpha`$ 0.5998 (example in 3.2).
  - **The double-sphere start in `utils.py` changed.** `utils.DoubleSphereModel.calibrate` used to start from $`f_0 = (w + h)/4`$ (560 px for 1280 × 960). On the `--coverage` set, that start ends in a wrong solution: $f = 578$ px and $\xi = 0.32$, with a low RMS of 0.07 px. It now starts from $`f_0 = \max(w, h)/\pi`$, as the fisheye calibration in 3.3, which reaches the true camera on both the default and the `--coverage` set. This change also applies to the repo's scripts (`-m 2`). Near the optical axis, the double sphere's focal length is about $`f/(1 + \xi)`$, so $`f`$ and $`\xi`$ can trade off against each other: a wrong solution can fit the data almost as well as the right one.
- **OpenCV's fisheye functions fail beyond $`\theta_d = 90^\circ`$.** `cv2.fisheye.undistortPoints` caps the distorted angle $`\theta_d`$ at 90°. For the default lens, $`\theta_d`$ reaches 90° at $`\theta = 84.07^\circ`$. Rays at 85°, 88° and 90° come back as 84.14°, 84.35° and 84.48° (measured, not read from the OpenCV source). `cv2.fisheye.calibrate` builds each view's starting pose from undistorted points, so a view with such corners can start from the wrong pose: before this limit, one `--coverage` view ended with a board pose hundreds of kilometres away (RMS 250 px), even with exact corners, and `cv2.fisheye.solvePnP` with the true intrinsics also got its pose wrong. So the generator keeps every fisheye corner at $`\theta_d < 88^\circ`$. Real fisheye lenses see beyond this, and boards there can break the repo's fisheye calibration in the same way.
- **No skew.** OpenCV's `calibrateCamera` cannot estimate skew, so the generator always uses $`\theta = 90^\circ`$.
- **Smooth lighting barely changes the corner error.** `cornerSubPix` is hardly affected by slow changes in brightness. On the default pinhole camera, `--light-gradient 0.6 --vignette 0.5 --noise 2` gives a corner error of 0.053 px mean and 0.21 px max, against 0.047 px and 0.17 px on clean images. Lighting matters most alongside noise, with darker areas having less contrast. Harsh lighting is a different matter (next item).
- **Shadows and strong glare break corner detection.** Measured with `verify_synthetic.py` (15 views per model, default cameras). Each cell gives the boards found (in brackets, how many of them only `findChessboardCornersSB` found), then the corner error mean / max over the boards found:

 | Effect | Pinhole | Fisheye | Double sphere |
 | --- | --- | --- | --- |
 | `--shadow 0.5` | 14 / 15 (8), 0.093 / 3.6 px | 15 / 15 (5), 0.10 / 3.6 px | 15 / 15 (7), 0.096 / 3.0 px |
 | `--shadow 0.8` (soft or hard edge) | 1 / 15 (1) | 0 / 15 | 2 / 15 (2) |
 | `--glare 100` | 15 / 15, 0.053 / 0.22 px | 15 / 15, 0.059 / 0.26 px | 15 / 15, 0.055 / 0.34 px |
 | `--glare 200` | 13 / 15 (11), 0.22 / 63 px | 10 / 15 (8), 0.22 / 26 px | 13 / 15 (11), 0.16 / 29 px |
 | `--exposure 1.5` | 15 / 15, 0.068 / 0.28 px | 15 / 15, 0.074 / 0.34 px | 15 / 15, 0.067 / 0.38 px |
 | `--exposure 2.5` | 15 / 15, 0.11 / 0.56 px | 15 / 15, 0.11 / 0.57 px | 15 / 15, 0.11 / 0.59 px |
 | `--shadow 0.6 --glare 150 --exposure 1.3 --noise 2` | 13 / 15 (13), 0.17 / 4.6 px | 11 / 15 (11), 0.17 / 4.4 px | 11 / 15 (11), 0.15 / 4.3 px |

  - A shadow edge makes `findChessboardCorners` miss many boards: with `--shadow 0.5` it found only 6, 10, and 8 of the 15 boards, and with the combined effects, none. With `--shadow 0.5` or higher, the shadowed white squares are darker than the gray background (128), which is likely the reason. The fallback, `findChessboardCornersSB`, recovers most boards up to `--shadow 0.5`, but almost none at `--shadow 0.8`. A corner close to the shadow edge can be off by several pixels.
  - Strong glare washes out the squares near its center: with `--glare 200` the black squares there turn almost white. `findChessboardCorners` found only 2 boards per model; the fallback finds most of the rest, but with some corners wrong by 26–63 px. Such a calibration is far off (for example, f is off by 31 px for pinhole).
  - Overexposure clips the white squares but leaves the corners usable, at about twice the clean error with `--exposure 2.5`.
  - The fallback accepts boards with badly wrong corners, and so do the repo's scripts, which use the same fallback. With harsh lighting, check the corner error, not only the number of boards found.
- **Long motion smear breaks corner refinement.** Measured with `verify_synthetic.py` on the default cameras:

 | Camera, `--motion` | Smear per view | Boards found | Corner error, mean / max |
 | --- | --- | --- | --- |
 | pinhole, 1° | 16–22 px | 15 / 15 | 0.037 / 0.37 px |
 | pinhole, 2° (5 views) | 36–44 px | 4 / 5 (2 only by `findChessboardCornersSB`) | 1.79 / 8.97 px |
 | fisheye, 1° | 5–8 px | 15 / 15 | 0.034 / 0.13 px |
 | double sphere, 1° | 5–9 px | 15 / 15 | 0.032 / 0.12 px |

 With a small smear, the error is even slightly lower than on clean images, as with `--blur`. In a separate test with 2° on the pinhole camera, `findChessboardCorners` still placed every corner within 3 px, but `cornerSubPix` (window 23 × 23 px) then moved some of them up to 12 px away, because the smear is longer than its window. Keep `motion_smear_px` well below the window width, including in real photos.
- **Still idealized.** The board is perfectly flat, the camera shakes at a steady speed, and the whole image is exposed at once (no rolling shutter), so real photos can still give larger errors than these images.

# To do
- Make a GUI like [ROS calibration library](https://github.com/ros-perception/image_pipeline/tree/noetic/camera_calibration) to visualize the calibration progress.
- Support full undistortion for wide-angle fisheye cameras.
- Support other calibration file formats (TXT, NPY, etc.)
- Support direct undistortion after calibration.
- Support higher-order distortion coefficients.
# Credit
The library is mostly based on [ROS calibration library](https://github.com/ros-perception/image_pipeline/tree/noetic/camera_calibration) 
