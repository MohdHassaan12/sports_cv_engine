# Computer Vision & AI Analytics Guide for Indian Games and Sports

This guide translates the two Computer Vision (CV) sports-analytics pipelines observed in [video_ocr_analysis.md](file:///Users/mdhassan/Developer/Computer_Vision/Sample_CV_videos/video_ocr_analysis.md) into practical, production-ready architectures for **Indian games and sports**—covering **Kabaddi**, **Kho-Kho**, **Cricket (Gully & Professional)**, **Badminton**, **Carrom**, **Kushti (Wrestling)**, **Mallakhamb**, and **Archery**.

It also details how **Google's Gemini Decisions API (`gemini-decision-1`)** and the **Google Developer Knowledge MCP** can be integrated as the rule-adjudication, event-classification, and developer-workflow layers on top of frame-level CV telemetry.

---

## 1. Baseline Patterns from the Reference CV Pipelines

From [video_ocr_analysis.md](file:///Users/mdhassan/Developer/Computer_Vision/Sample_CV_videos/video_ocr_analysis.md), we have two complementary CV blueprints:

| Dimension | Pipeline A (Video 1: POV Tennis Sensor HUD) | Pipeline B (Video 2: 3D Ball & Goal-Line Telemetry) |
| :--- | :--- | :--- |
| **Core Focus** | Player action/stroke classification, impact speed, and 2D court placement | 3D spatial localization `(X, Y, Z)`, ball/object kinematics, and line-crossing adjudication |
| **Observed Metrics** | `strokes` count, `forehand / backhand` split, `shot speed` (`59–113 km/h`), `speed history` bar chart, `shot placement` court dots | `SHOT SPEED` (`189 km/h`), `CURRENT SPEED`, `BALL PX`, `BALL DISTANCE TO GOAL LINE` (`11.7 M → 0.0 M`), `X, Y, Z` coords, `CROSS AT X, Z`, `GOAL?` (`GOAL!` / `NO`) |
| **Primary CV Tasks** | Temporal action recognition, audio-visual impact sync, 2D homography projection | High-FPS small-object detection, 3D trajectory estimation, plane/line intersection, state-machine officiating |
| **Best Suited For** | Coaching feedback, technique breakdown, rally/session summaries | Automated officiating (DRS/VAR-lite), boundary/foul calls, broadcast telemetry |

Combining **Pipeline A (Biomechanics & Action HUD)** + **Pipeline B (3D Geometry & Line-Crossing)** gives a unified template applicable to almost every Indian sport.

---

## 2. Core CV Building Blocks & Model Stack

Before diving into individual sports, here is the reusable technical stack:

1. **Object & Player Detection + Multi-Object Tracking (MOT)**
   - **Models:** `YOLO11` / `YOLOv8` / `RT-DETR` for players, limbs, balls, coins, and equipment; `ByteTrack`, `BoT-SORT`, or `OC-SORT` for identity persistence across occlusions.
   - **High-Speed Small Objects (Motion Blur):** `TrackNetV2` / `TrackNetV3` (heatmap-based multi-frame input `[t-2, t-1, t]` specifically built for tiny, blurred shuttlecocks, cricket balls, and arrows).
2. **2D & 3D Human Pose Estimation / Mesh Recovery**
   - **2D Pose (Fast/Edge):** `RTMPose` (MMPose), `YOLO11-Pose`, `MediaPipe BlazePose` (mobile/on-device).
   - **3D Pose & Contact-Heavy Grappling:** `MotionBERT` / `VideoPose3D` (2D-to-3D lifting), or `ROMP` / `BEV` / `WHAM` (SMPL/SMPL-X 3D body mesh recovery for Kushti and Kabaddi tackles where 2D keypoints fail due to overlap).
3. **Court, Mat, Pitch & Board Calibration (Homography & PnP)**
   - **2D Homography:** Detect 4+ known court/mat/board corners (using `HRNet` or custom keypoint detector) to compute the $3\times 3$ homography matrix $H$, mapping image pixels `(u, v)` to metric ground coordinates `(X, Y)`.
   - **3D Localization (`X, Y, Z`):** Use Perspective-n-Point (`cv2.solvePnP`) with known physical dimensions (e.g., Kabaddi mat `13m × 10m`, Cricket pitch `20.12m`, Badminton court `13.4m × 6.1m`) to estimate camera extrinsics, then triangulate (multi-camera) or fit parabolic/aerodynamic physics (single-camera) to recover height `Z`.
4. **Temporal Action Recognition & Audio-Visual Fusion**
   - **Skeleton-Based:** `ST-GCN` / `PoseC3D` (invariant to background/clothing, robust in crowded scenes).
   - **RGB Video-Based:** `VideoMAE`, `TimeSformer`, `SlowFast` for nuanced multi-person interactions.
   - **Audio-Visual Event Spotting:** Lightweight 1D CNN / Mel-spectrogram peak detector synced with video frames to pinpoint exact impact frames (bat-on-ball nick, shuttle smash, carrom striker hit, bowstring release).
5. **Line-Crossing & Boundary Adjudication**
   - Sub-frame linear/spline interpolation of the foot, hand, or ball center `(X(t), Y(t), Z(t))` against virtual boundary planes (e.g., `Y = Y_baulk`, `X = X_sideline`).
   - Ground-contact disambiguation: check vertical ankle/toe keypoint velocity (`dZ/dt ≈ 0` or `dv/dt ≈ 0`) and foot-shadow proximity so an airborne foot over a line isn't falsely flagged as a touch.
6. **Edge & Mobile Deployment (Grassroots / Gully / Academies)**
   - Export models to `ONNX Runtime`, `TensorRT` (Jetson/GPU), `LiteRT` (formerly TFLite), `ExecuTorch`, or `CoreML` for 30–120 FPS inference on mid-range smartphones.

---

## 3. Sport-by-Sport CV Implementation Guide

### 3.1 Kabaddi (Mat & Circle Kabaddi)
Kabaddi is one of the highest-value targets for CV because officiating errors around **baulk lines, bonus lines, lobbies, and touches** happen in fractions of a second under heavy occlusion.

- **Mapping Pipeline A (Action & HUD):**
  - **Skill Classification:** Raider attacks (`Hand Touch`, `Toe Touch`, `Back Kick`, `Dubki`, `Running Hand Touch`) and Defender tackles (`Ankle Hold`, `Thigh Hold`, `Chain Tackle`, `Block`, `Dash`).
  - **Telemetry HUD:** Live Raid Clock (`30s`), Raider Peak Speed (`km/h`), Mat Occupancy Heatmap, Raid Success Rate by Zone (Left/Center/Right cover).
- **Mapping Pipeline B (3D Localization & Line-Crossing):**
  - **Virtual Mat Lines:** Homography maps the `13m × 10m` (Men) / `12m × 8m` (Women) mat to metric `(X, Y)`.
  - **Baulk Line & Bonus Line `CROSS DETECTOR`:**
    - *Baulk Line (`3.75m` from midline):* Verify at least one foot completely crosses `Y_baulk` while no body part is out of bounds.
    - *Bonus Line (`4.75m` from midline, active when ≥6 defenders):* Requires **one foot fully grounded past the bonus line while the other foot is simultaneously in the air**. CV checks `Y_foot1 > Y_bonus` AND `Z_foot2 > threshold` (ankle-to-ground distance).
  - **Lobby & End-Line Out-of-Bounds:** Track all players' `(X, Y)` foot contacts relative to `X_sideline` / `X_lobby` (lobby only becomes active *after* a legal struggle/touch—modeled as a state machine).
- **Recommended Models & Edge Cases:**
  - `YOLO11` + `OC-SORT` (better than ByteTrack for non-linear, rapid direction reversals).
  - `ROMP` / `BEV` or `ViTPose` + `ST-GCN` for tangled multi-player tackles ("struggle" phase).
  - **Failure Mode:** Heavy limbs occlusion during a 4-defender chain tackle -> mitigate with elevated dual-angle cameras (endline + sideline) and temporal action windows.

---

### 3.2 Kho-Kho
Kho-Kho features rapid linear sprints, sudden 180° turns, pole dives, and strict directional/lane rules.

- **Mapping Pipeline A (Action & HUD):**
  - **Skill & Role Classification:** `Pole Dive`, `Sky Dive`, `Tapping`, `Fake Kho`, `Chain/Ring Defense`.
  - **Telemetry HUD:** Chaser reaction time (ms from `"Kho!"` tap to sprint start), Runner vs. Chaser peak speed (`km/h`), survival time per defender, and chaser-zone heatmap.
- **Mapping Pipeline B (3D Localization & Line-Crossing):**
  - **Center Lane & Cross-Lane Geometry:** Homography calibrates the `27m × 16m` court, `24m` central lane, and `8` cross-lanes (`30cm` wide).
  - **Legal "Kho" & Direction Rule:** Track the active chaser's facing vector (shoulder/hip orientation from pose) and hand-to-back contact with a seated chaser. Flag fouls if the active chaser crosses the center lane or reverses direction without touching the pole.
  - **Out-of-Bounds & Pole Touch:** Distance-to-pole (`0.0 M`) and boundary-line `CROSS DETECTOR` for defenders dodging near the free zone.
- **Recommended Models:**
  - Elevated wide-angle overhead/sideline camera + `YOLO11` + `ByteTrack` (since players wear numbered bibs and spread across a large court).
  - `RTMPose` for torso orientation vector (`cos θ` relative to center lane) to detect illegal direction changes.

---

### 3.3 Cricket (Gully Cricket to Professional)
Cricket is the quintessential application for **Pipeline B** (Hawk-Eye/Ball-Tracking) combined with **Pipeline A** (Batting/Bowling Biomechanics).

- **Mapping Pipeline A (Action & HUD):**
  - **Stroke & Delivery Classification:** `Cover Drive`, `Pull`, `Cut`, `Sweep`, `Flick`, `Defensive Block`; Bowling type (`Pace`, `Off-Spin`, `Leg-Spin`, `Yorker`, `Bouncer`).
  - **Biomechanics:** Bowler's elbow extension angle between upper arm and forearm from release-window 3D pose (checking the `15°` ICC legality threshold).
  - **Placement HUD:** **Wagon Wheel** (2D/3D shot direction & distance) and **Pitch Map** (ball bounce `(X, Y)` heatmap: Yorker, Full, Good Length, Short).
- **Mapping Pipeline B (3D Ball Trajectory & Line-Crossing):**
  - **3D Ball Coordinates `(X, Y, Z)`:** Track ball from bowler's hand -> pitch bounce -> stumps/bat.
  - **Dual Speed Telemetry:** Release speed (`SHOT SPEED`, e.g., `142 km/h`) vs. post-bounce speed (`CURRENT SPEED`), plus swing/seam deviation angle.
  - **Line-Crossing Adjudication (`CROSS DETECTOR`):**
    - *Front-foot No-Ball:* Popping crease plane check at the exact frame of front-foot landing (`Z_heel ≈ 0`).
    - *Run-Out / Stumping:* Bat/foot `(X, Y)` vs. popping crease line at the exact frame bails dislodge.
    - *Boundary (4 vs. 6) & Fielder Rope Contact:* Foot-rope intersection check while ball is in hand.
    - *LBW Ball-Tracking:* Fit aerodynamic/gravity curve to pre-impact 3D points `(X, Y, Z)` and project forward to the `Y = Y_stumps` plane (`IMPACT?`, `WICKETS: HITTING / MISSING`).
- **Gully / Amateur Cricket Adaptation (Single Smartphone):**
  - Auto-detect pitch length using two known markers (stumps or chalked crease) via `PnP` + `TrackNetV3` (60–120 FPS phone slow-mo).
  - Audio-visual **UltraEdge-lite**: smartphone mic spectrogram synced with bat-ball proximity to detect faint nicks.

---

### 3.4 Badminton
Directly extends **Video 1 (Tennis POV/Broadcast)** + **Video 2 (3D Trajectory & Line-Crossing)**, with one major CV challenge: **shuttlecocks are tiny, white, and exceed 400 km/h**, causing severe motion blur.

- **Mapping Pipeline A (Action & HUD):**
  - **Stroke Classification:** `Smash`, `Clear`, `Drop Shot`, `Net Kill`, `Drive`, `Lift`, `Backhand Serve`.
  - **Telemetry HUD:** Smash speed (`km/h`), rally length, forehand/backhand ratio, shot placement heatmap on opponent's half (`13.4m × 6.1m` court).
- **Mapping Pipeline B (3D Shuttle & Line-Crossing):**
  - **Shuttle 3D Trajectory:** Multi-frame `TrackNetV2/V3` recovers `(u, v)` even when the shuttle is a 20-pixel streak; parabolic drag physics estimates `(X, Y, Z)` and net clearance height (`Z - 1.55m`).
  - **Automated Line Judge (`IN` / `OUT`):** Homography-calibrated singles (`5.18m` wide) and doubles (`6.1m` wide) sidelines + back boundary line. On shuttle bounce (`dZ/dt` sign reversal), compute exact landing `(X, Y)` vs. line width (`40mm`).

---

### 3.5 Carrom
Carrom is an ideal tabletop CV use case because a single overhead camera (or angled tripod + perspective warp) gives a clean, occlusion-free view of the `74cm × 74cm` playing surface.

- **Mapping Pipeline A (Action & HUD):**
  - **Shot Classification:** `Direct Cut`, `Rebound`, `Follow-through`, `Connection Shot`, `Break Shot`, `Board Clear`.
  - **Telemetry HUD:** Striker release speed (`km/h`), shot accuracy %, coin-pocketed count (`White / Black / Queen`), and striker placement heatmap along the baseline.
- **Mapping Pipeline B (2D/3D Coin Tracking & Line-Crossing):**
  - **Coin & Striker Detection:** Lightweight `YOLO11-nano` or circle-Hough + color/class classifier (`Striker`, `White`, `Black`, `Queen`) running at 60+ FPS.
  - **Baseline & Foul Detection (`CROSS DETECTOR`):**
    - Verify striker sits cleanly between the two baseline circles (`touching both lines`) before release.
    - Detect **Pocket Entry** (`GOAL!` equivalent) when a coin's center crosses a corner pocket radius and disappears (`BALL PX → --`).
    - Flag **Striker Pocketed** or **Thumbing/Elbow Foul** (hand pose crossing the diagonal foul line).

---

### 3.6 Kushti (Pehlwani / Mud & Mat Wrestling)
Kushti involves extreme close-body contact, overlapping limbs, and low-contrast mud (*akhada*) or circular mat environments.

- **Mapping Pipeline A (Action & HUD):**
  - **Technique & Hold Recognition:** `Dhobi Pachad`, `Kalajangh`, `Tang`, `Single/Double-Leg Takedown`, `Suplex`, `Ground Control`.
  - **Telemetry HUD:** Control time (top vs. bottom), aggression/passivity score, takedown attempts, and mat-zone heatmap.
- **Mapping Pipeline B (Zone-Crossing & Pin Detection):**
  - **Circular Mat Boundary (`9m` diameter, `1m` passivity zone):** Polar homography converts `(X, Y)` to radial distance `R` from mat center. Triggers `OUT OF BOUNDS` / `PASSIVITY ZONE` when `R > 3.5m` or `R > 4.5m`.
  - **Pin / Fall Detection (`GOAL!` equivalent):** Use 3D human mesh recovery (`BEV` / `WHAM`) to estimate both shoulder keypoints' height `Z_left_shoulder, Z_right_shoulder` relative to the mat plane (`Z ≈ 0`) and torso normal vector pointing upward for `≥ 1–2s`.

---

### 3.7 Mallakhamb (Pole, Hanging, and Rope)
Mallakhamb is a pure **3D biomechanics, balance, and artistic-judging** sport.

- **Mapping Pipeline A (Skill & Form HUD):**
  - **Skill Classification:** `Dasrang`, `Bagli`, `Padmasana`, `Tarasu`, `Guru Pakad`, `Chidiya`.
  - **Biomechanics Telemetry:** Joint extension angles (knee/elbow straightness), Center of Mass (CoM) offset relative to the vertical pole axis, hold duration (seconds), and transition smoothness.
- **Mapping Pipeline B (3D Pose & Axis Deviation):**
  - **Pole/Rope Axis Calibration:** Detect the vertical wooden pole (`~2.6m` high) as the `Z`-axis reference (`X=0, Y=0`).
  - **3D Stability Scoring:** Track 3D CoM `(X, Y, Z)` and body symmetry; flag micro-tremors or alignment drift during static holds to assist judges with objective deduction metrics.

---

### 3.8 Archery (Recurve & Compound)
Archery pairs **archer biomechanics** (Pipeline A) with **sub-millimeter target scoring** (Pipeline B).

- **Mapping Pipeline A (Biomechanics HUD):**
  - **Shot Cycle Phases:** `Stance → Set → Draw → Anchor → Aim/Hold → Release → Follow-through`.
  - **Telemetry:** Draw-length consistency, bow-arm tremor variance (`px/mm` over the last `1.5s` before release), shoulder-line alignment angle, and release consistency.
- **Mapping Pipeline B (Target Impact & Dispersion):**
  - **Target Homography:** Rectify the angled camera view of the `122cm` (outdoor) or `40cm` (indoor) 10-ring target face into a canonical circle.
  - **Arrow Tip Localization:** Frame-differencing + `YOLO11` arrow-nock/shaft line extrapolation to find the exact shaft-target intersection `(X, Y)` and score (`10, X, 9, 8...`), generating an MPI (Mean Point of Impact) dispersion heatmap.

---

### 3.9 Quick-Reference Summary Matrix

| Sport | Video 1 Pattern (Action & HUD) | Video 2 Pattern (3D & Line-Crossing) | Primary CV Models | Hardest CV Challenge |
| :--- | :--- | :--- | :--- | :--- |
| **Kabaddi** | Raid/tackle skill class, raid timer, mat heatmap | Baulk, Bonus (foot-lift), Lobby & End-line crossing | `YOLO11` + `OC-SORT`, `ViTPose`/`BEV`, `ST-GCN` | Multi-body occlusion in tackles |
| **Kho-Kho** | Dive/tap class, chaser speed, reaction time | Center-lane, pole touch, Kho contact & direction | `YOLO11` + `ByteTrack`, `RTMPose` | Detecting subtle "Kho" hand-off & torso turn |
| **Cricket** | Shot/bowling class, 15° elbow check, Wagon Wheel | 3D `(X,Y,Z)` ball path, LBW, No-ball crease, Boundary | `TrackNetV3`, `PnP` + Kalman, `YOLO11-Pose` | Tiny fast ball blur + single-cam depth |
| **Badminton** | Smash/drop/clear class, smash speed, court dots | Shuttle 3D arc, net clearance, In/Out line call | `TrackNetV3`, `RTMPose`, Homography | 400+ km/h shuttle blur & white background |
| **Carrom** | Shot type, striker speed, pocketed count | Coin `(X,Y)` tracking, pocket entry, baseline foul | `YOLO11-nano` + Homography | Fast overlapping coin collisions |
| **Kushti** | Takedown/hold class, control time, zone map | `9m` circle out-of-bounds, shoulder-to-mat pin | `BEV`/`WHAM` (3D Mesh), `PoseC3D` | Extreme limb entanglement & mud contrast |
| **Mallakhamb** | Skill classification, hold timer, joint angles | 3D CoM `(X,Y,Z)` vs. pole axis, tremor variance | `ViTPose` + `MotionBERT` (3D) | Upside-down / occluded pole poses |
| **Archery** | Draw/anchor/release phases, bow-arm tremor | Target homography, arrow impact `(X,Y)`, 10-ring score | `RTMPose`, `YOLO11` + Line-fit | Sub-millimeter arrow grouping on target |

---

## 4. Integrating Google's Gemini Decisions API & Developer Knowledge MCP

### 4.1 Current Tool & MCP Status in This Environment
- **Google Developer Knowledge MCP (`google-developer-knowledge`):** Not currently installed/active in this session's MCP server list.
- **Gemini Decisions API (`gemini-decision-1`):** Not exposed as a built-in MCP tool in this session; it is accessed via Google AI Studio (`/v1beta/decisions`) using the official `google-genai` Python SDK.
- **Security Note:** Never hardcode or commit your API key into source files or Markdown guides. Store it in environment variables (`GEMINI_API_KEY` or `GOOGLE_API_KEY` for AI Studio; `DEVELOPER_KNOWLEDGE_API_KEY` for Cloud Console).

---

### 4.2 Role of Gemini Decisions API (`gemini-decision-1`) in Sports CV
Traditional CV models (`YOLO`, `TrackNet`, `RTMPose`) excel at **30–120 FPS spatial geometry**, but writing brittle `if/else` heuristics for nuanced sports rules (e.g., *"Was that a legal Kabaddi struggle before entering the lobby?"* or *"Was the cricket fielder in full control before touching the rope?"*) is error-prone.

The **Gemini Decisions API** (`gemini-decision-1`) solves this by acting as a **low-latency (~150–250 ms), structured multimodal adjudication layer** triggered only on key event windows (1–3 second video clips + serialized CV telemetry JSON). Unlike chat LLMs, it outputs **calibrated probabilities (0.0–1.0)** in a single forward pass with **$0 output token cost**, supporting up to **1,000 parallel questions** per request across three primitives:

1. **`noul` (Binary Yes/No):**
   - *Kabaddi:* `"Did the raider's left foot touch the bonus line while their right foot was completely off the mat?"`
   - *Cricket:* `"Did the fielder's foot touch the boundary cushion while they were in contact with the ball?"`
   - *Kho-Kho:* `"Did the active chaser change direction without touching the pole?"`
2. **`choice` (2–255 Fixed Options):**
   - *Kabaddi Skill:* `["Hand Touch", "Toe Touch", "Ankle Hold", "Thigh Hold", "Back Kick", "Dubki", "Chain Tackle", "No Contact"]`
   - *Cricket Shot:* `["Cover Drive", "Pull Shot", "Cut Shot", "Sweep", "Lofted Straight", "Defensive Block", "Leave"]`
3. **`score` (Ordered Rubric, e.g., 1–10):**
   - *Mallakhamb / Coaching:* `"Rate the athlete's body alignment and extension stability on a scale from 1 (unstable/bent) to 10 (competition-perfect)."`

#### Example Python Integration (`google-genai` SDK)
```python
import os
from google import genai
from google.genai import types

# Reads GEMINI_API_KEY from environment automatically (never hardcode keys)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# Assume `event_clip_bytes` is a 2-second MP4 triggered by the CV Cross Detector
# and `telemetry_json` contains the CV-extracted (X, Y, Z) & pose metrics.
response = client.decisions.create(
    model="gemini-decision-1",
    contents=[
        types.Part.from_bytes(data=event_clip_bytes, mime_type="video/mp4"),
        f"CV Telemetry Context: {telemetry_json}",
    ],
    questions=[
        {
            "id": "bonus_line_legal",
            "type": "noul",
            "prompt": "Did the raider's front foot cross the bonus line while the trailing foot was airborne?"
        },
        {
            "id": "raid_skill",
            "type": "choice",
            "prompt": "Classify the primary Kabaddi skill executed in this clip.",
            "options": ["Hand Touch", "Toe Touch", "Ankle Hold", "Thigh Hold", "Dubki", "No Contact"]
        },
        {
            "id": "form_score",
            "type": "score",
            "prompt": "Rate balance and execution quality from 1 to 10.",
            "scale": 10
        }
    ]
)

# Use calibrated probabilities directly in backend officiating / HUD logic
for q_id, result in response.results.items():
    print(q_id, result)
```

---

### 4.3 Role of Google Developer Knowledge MCP
The **Google Developer Knowledge MCP** (`https://developerknowledge.googleapis.com/mcp`) connects your IDE or AI agent directly to official, up-to-date Google developer documentation (MediaPipe, LiteRT/TFLite, Vertex AI, Gemini API, Android/Flutter camera pipelines, Firebase).

**Setup Steps (for your local environment):**
1. In **Google Cloud Console**, select/create a project and enable the **Developer Knowledge API**.
2. Create an API key under **IAM & Admin → Credentials** and restrict it strictly to the **Developer Knowledge API**.
3. Configure your MCP client (without committing the key to git):
   ```json
   {
     "url": "https://developerknowledge.googleapis.com/mcp",
     "headers": {
       "X-Goog-Api-Key": "${DEVELOPER_KNOWLEDGE_API_KEY}"
     }
   }
   ```
4. **How it helps your CV build:** Query it while coding to pull exact MediaPipe Pose Landmarker configs, LiteRT GPU delegate flags for Android smartphones, or `google-genai` Decisions API schemas without stale boilerplate.

---

## 5. End-to-End Reference Architecture

```mermaid
flowchart LR
    A["Camera / Smartphone Feed (60-120 FPS)"] --> B["CV Edge Layer: YOLO11 / TrackNetV3 / RTMPose"]
    B --> C["Geometry & Physics: Homography + PnP (X, Y, Z) + Kalman"]
    C --> D{"Event / Cross Detector Triggered?"}
    D -- "Continuous" --> E["Real-Time HUD Overlay (Speed, Heatmaps, Counters)"]
    D -- "Line Cross / Foul / Skill Window (1-3s)" --> F["Gemini Decisions API (gemini-decision-1)"]
    F --> G["Rule Adjudication (noul / choice / score) + Coaching Insights"]
    G --> E
```

### Recommended Build Sequence for an MVP
1. **Start with Geometry (Pipeline B):** Pick one sport with clean lines (e.g., **Carrom**, **Badminton**, or **Kabaddi mat**), calibrate 4 corners via homography, and build the `CROSS DETECTOR` + speed HUD.
2. **Add Pose & Action (Pipeline A):** Layer `RTMPose` / `YOLO11-Pose` to classify 3–5 core actions and generate the placement/zone heatmap.
3. **Add Decisions API Adjudication:** Trigger `gemini-decision-1` only on boundary/foul/contested events so your pipeline stays real-time at 60 FPS while gaining human-level rule reasoning at minimal cost.
