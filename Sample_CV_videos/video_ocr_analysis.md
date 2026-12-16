# Sample CV Videos — Detailed Vision & OCR Analysis

Generated using `flash_lite` subagents for all `.mp4` files in `/Users/mdhassan/Developer/Computer_Vision/Sample_CV_videos/`.

---

## Video 1: `SaveInta.com_AQNqqEAvtHUoh_LxYLbLvDKlfIBy8vxoDNya1hXoYyalVcOgiL5DHB5bb5KFJM5y-QpRgIo9-FpCV45x-HIFsWitK66_8PnEdfZBO6M.mp4`

### 1. Overall Summary / Topic
- **Topic:** A first-person (POV) tennis practice session or match recording overlaid with a real-time smart tennis sensor or app interface (smart tennis sensor dashboard).
- **Core Activity:** The player hits various tennis strokes (forehands and backhands) while the on-screen heads-up display (HUD) tracks and displays statistics including total stroke counts, forehand vs. backhand breakdown, individual shot speeds (in km/h), speed history graphs, and shot placement/heatmap indicators.
- **Visual Style:** Square aspect ratio (720x720), vertical POV action camera perspective mounted on the player/racquet combined with a sports-analytics telemetry UI overlay.

### 2. Chronological Scene-by-Scene / Timestamped Breakdown
- **0:00 – 0:03 (Beginning / Setup):**
  - **Visuals:** The video starts with a POV view looking down at a tennis court or tennis gear. The telemetry UI frame appears around the video showing dashboard containers for `strokes`, `forehand / backhand`, `shot speed`, `speed history`, and `shot placement`.
- **0:03 – 0:06 (Early Rallies):**
  - **Visuals:** The player begins hitting shots. The camera moves dynamically with racquet swings. UI elements activate, incrementing stroke counts and showing initial speed readings.
- **0:06 – 0:12 (Mid Session - Rally Intensifies):**
  - **Visuals:** Rapid exchange of forehands and backhands. The `shot speed` metric fluctuates with each hit (e.g., `59 km/h`, `64 km/h`, `72 km/h`). The `speed history` graph populates with vertical bars representing stroke velocities.
- **0:12 – 0:18 (Peak Shots & Placement Tracking):**
  - **Visuals:** Harder hits are registered, pushing speeds higher (e.g., `77 km/h`, `87 km/h`, up to `96 km/h`). The `shot placement` map at the bottom displays dots showing where balls landed relative to the court diagram.
- **0:18 – 0:23 (Final Rallies & Wrap-up):**
  - **Visuals:** Final series of shots bringing total stroke count up (reaching `11` strokes total: `5` forehands / `6` backhands, with peak speed hitting `113 km/h`). The video concludes with the telemetry dashboard fully populated.

### 3. Complete, Verbatim OCR of On-Screen Text (In Order of Appearance)
- **Top / Header Section:**
  - `strokes`
  - `forehand / backhand`
  - `shot speed`
- **Dynamic Telemetry Values (incrementing across frames):**
  - Total Strokes count: `0` progressing through `1`, `2`, `3`, `4`, `8`, `9`, `10`, `11` (`sal`)
  - Forehand / Backhand ratio: `0/20` -> `1/20` -> `2/1` -> `3/1` -> `3/2` -> `4/2` -> `4/3` -> `5/3` -> `5/4` -> `5/5` -> `5/6`
  - Shot Speed (km/h): `59 km/h`, `64 km/h`, `72 km/h`, `75 km/h`, `78 km/h`, `87 km/h`, `96 km/h`, `113 km/h`
- **Lower Dashboard Sections:**
  - `speed history` (bar chart showing velocity distribution)
  - `shot placement` (court diagram with hit location markers/dots)
  - Footer icons and telemetry branding markers (`23°`, etc.)

### 4. Audio / Narration / Sound Cues
- **Sound Cues:** Distinct crisp acoustic tennis ball impacts ("thwack" / pop sounds) matching each racquet strike, accompanied by ambient outdoor court sounds (wind, footsteps, ball bouncing) and subtle modern digital UI sound effects when stats update on screen. No formal voiceover narration is present.

---

## Video 2: `SaveInta.com_AQOQCs95HVub6VJJDefDZpThGqXFl0gUTxGXxiW4PIRJUNFBkeyEfEuJjuN6dq-85DeZWNkvhDSvCpneL8p6sDpSCQxQR8mR7aBYOkQ.mp4`

### 1. Overall Summary / Topic
The video is a **Computer Vision and Sports Analytics demonstration/simulation clip** showcasing a real-time AI-powered ball tracking and goal-line technology system. It overlays telemetry metrics (shot speed, current speed, 3D spatial coordinates `X, Y, Z`, ball distance to the goal line, cross detector status, and goal determination) on top of video footage of soccer/football penalty kicks or shots on goal.

### 2. Chronological Scene-by-Scene / Timestamped Breakdown
- **0.0s – 1.5s (Clip 1 - Pre-shot & Initialization):**
  - **Visuals:** A square (720x720) interface displaying a soccer ball on a pitch. UI overlays show telemetry panels with initial values (`SHOT SPEED: -- KM/H`, `CURRENT SPEED: @ KM/H`, `BALL PX: 59.0`, `BALL DISTANCE TO GOAL LINE: 11.7 M`, `X: -1.43M Y: -11.74M Z: 0.14M`, `CROSS DETECTOR: ACTIVE`, `FRAME 8 / 148`).
- **1.5s – 4.5s (Clip 1 - Shot Execution & Goal):**
  - **Visuals:** The ball is struck. The UI updates dynamically in real-time as the ball moves toward the goal:
    - Shot speed registers at **189 KM/H**.
    - Current speed fluctuates (e.g., `42 KM/H`, `13 KM/H`, `11 KM/H`).
    - Distance to goal line decreases from `4.9 M` down to **0.0 M**.
    - `X, Y, Z` coordinates update continuously.
    - A highlight/detection marker activates: `CROSS AT X: -3.41M Z: 0.47M` and a flashing **`GOAL!`** banner appears.
- **5.0s – 6.5s (Clip 2 - Second Sequence Initialization):**
  - **Visuals:** Transition to a second shot scenario. Telemetry resets: `SHOT SPEED: -- KM/H`, `BALL DISTANCE TO GOAL LINE: 12.2 M`, `GOAL? NO`, `CROSS DETECTOR: ACTIVE`, `FRAME 10 / 181`.
- **7.0s – 11.1s (Clip 2 - Second Shot Execution & No Goal):**
  - **Visuals:** A second shot is taken:
    - Shot speed registers at **141 KM/H** / **145 KM/H**.
    - Current speed updates (`37 KM/H`, `23 KM/H`, `16 KM/H`, `24 KM/H`).
    - Distance to goal line decreases (`4.2 M`, `5.3 M`, `1.5 M`, `0.2 M`).
    - `GOAL? NO` status is confirmed with `CROSS DETECTOR: ACTIVE`.

### 3. Complete, Verbatim OCR (On-Screen Text in Order of Appearance)
- **Header / Static Labels:**
  - `SHOT SPEED`
  - `CURRENT SPEED:`
  - `BALL PX:`
  - `BALL DISTANCE TO GOAL LINE`
  - `X: [...] Y: [...] Z: [...]`
  - `CROSS DETECTOR: ACTIVE`
  - `GOAL?`
  - `GOAL!` / `NO`
  - `CROSS AT X: [...] Z: [...]`
  - `FRAME X / Y`
- **Dynamic Values Observed Across Frames:**
  - `-- KM/H` / `189 KM/H` / `141 KM/H` / `145 KM/H`
  - `@ KM/H` / `42 KM/H` / `13 KM/H` / `11 KM/H` / `17 KM/H` / `37 KM/H` / `23 KM/H` / `16 KM/H` / `24 KM/H`
  - `BALL PX: 59.0` / `60.0` / `39.0` / `32.0` / `23.0` / `24.0` / `28.0` / `27.0` / `62.0` / `66.0` / `22.0` / `20.0` / `--`
  - Distances: `11.7 M` / `4.9 M` / `10.0 M` / `0.0 M` / `12.2 M` / `4.2 M` / `5.3 M` / `1.5 M` / `0.2 M`
  - Coordinates (`X, Y, Z`): e.g., `X: -1.43M Y: -11.74M Z: 0.14M`, `X: -1.76M Y: -8.19M Z: 0.54M`, `X: -3.34M Y: -4.94M Z: 0.40M`, `X: -2.08M Y: -4.35M Z: 1.40M`, `X: -1.91M Y: -12.21M Z: 0.11M`, `X: -0.83M Y: -5.62M Z: 2.77M`, `COORDS: UNKNOWN`
  - Cross/Goal status: `CROSS AT X: -3.41M Z: 0.47M`, `GOAL!`, `NO`
  - Frame counters: `FRAME 8 / 148`, `FRAME 23 / 148`, `FRAME 68 / 148`, `FRAME 83 / 148`, `FRAME 10 / 181`, `FRAME 70 / 181`, `FRAME 160 / 181`

### 4. Audio / Narration / Sound Cues
- **Audio Track:** AAC Stereo (44.1 kHz).
- **Content:** Contains no human speech or narration. Background audio consists of ambient pitch sound effects, subtle mechanical/electronic UI blips, and impact/kick sound effects corresponding to the ball strikes.
