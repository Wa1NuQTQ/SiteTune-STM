# SiteTune-STM

SiteTune-STM is a Windows desktop application for molecular manipulation with a Nanonis scanning tunneling microscope. Use **I–V spectroscopy** to apply a bias at a selected molecular site, or **Quantum corral** to remove molecules inside a protected boundary. Both modes use a sample map, oriented molecular boxes and a record of each acquisition.

## Run

In an Anaconda Prompt, open the project directory and run the following commands. The environment uses Python 3.12. The DBPE detector and both double-tip models are included.

```bat
conda env create -f environment.yml
conda activate sitetune-stm
python -m sitetune_stm
```

After setup you can also double-click `Start-SiteTune-STM.cmd`. You can open sessions, label frames and review records offline. For a separate image workspace, use `python -m sitetune_stm.image_tests --workspace "D:\STM-workspace"`.

In that workspace, **Detect** uses the bundled oriented-box model on square images unless you select another checkpoint. Use 7 × 7 nm DBPE frames for the bundled model. Imported images have pixel coordinates only. For oriented-box training, use **Label and train** in the main window. The separate workspace offers legacy training only when its detector and DINO weights are present.

### Connect an instrument

Enable the Nanonis TCP interface. Click **Connect** and enter the actual RT Engine build from **Nanonis → Help → About**. If the configured version differs, check both numbers before accepting the change. The application stores the confirmed version in the active TOML file. The controller accepts hardware ports only.

For a verified build you can supply the number and its source at startup. Replace both example values with the instrument readout.

```bat
python -m sitetune_stm --actual-build 13520 --version-evidence "RT Engine R13520 verified in Nanonis Help/About"
```

No configuration file is required. The application checks `sitetune-stm.toml` first and accepts `restolo.toml` from older installations. With `--config`, relative paths resolve from that file's directory. Command-line connection settings take precedence. Run `python -m sitetune_stm --help` for the available options.

## Scan and label

Choose a session and a mode in the top bar. Open **Sample scan** to set the center and start a survey. **Overview only** skips local acquisition. Double-click a scanned cell to open its full-resolution image.

- **Scan settings** apply to both modes. Frames are 512 × 512 pixels. The defaults are 210 s per overview and 105 s per local frame. Blank imaging fields use the instrument readback. A speed change in Nanonis applies to the current frame. The next frame uses the planned duration.
- **Stability** requires two consecutive clear frames before manipulation. The default drift limit is 5 px. Each sequence allows 2–5 frames, with a default of 5. A clear post-scan can be assessed immediately.
- **Label and train** uses three clicks per molecule. Mark its center, one end of the long axis and a side of the box. In I–V mode, **Before** and **After** keep separate labels. Only completed frames enter training. Use **Finish frame** for manual labels or **Verify frame** after checking suggestions.

## I–V spectroscopy

1. In **Manipulation → Experiment map**, set the center, size and signed site offset. The default area is 21 × 21 nm. The survey selects 7 × 7 nm cells with at least 95% assembly coverage and at least 90% in each quadrant. If no cell qualifies, the survey is saved and the run ends.
2. Cyan circles show predicted sites. Yellow crosses mark recorded sites. Each experiment acquires a fresh stable pre-scan. The eligible site closest to the cell center wins, with confidence breaking ties. The default offset is 0.6 nm along the long axis. Change the sign to switch ends or use zero for the center. The axis alone cannot identify a chemical end group.
3. Check **Settings** for scan parameters, sweep limits and setpoints. **Start I–V** runs one native sweep per eligible cell. The software checks the tip position, setpoint, tip lift and feedback state. It monitors the current trend, noise and starting baseline, and requests a stop on a qualifying rise or drop.
4. After a normal or jump-triggered stop, the software verifies the end state and restores the planned imaging conditions before rescanning. The post-scan follows a 3 s wait. **History** shows the measured traces and before/after images. Review never reapplies bias.

**Manual stop** cancels the queue. If stopped after tip lift, feedback can still be off. When a restoration warning appears, verify Z, tip lift, feedback, bias and current in Nanonis before continuing.

### Reading molecular changes

The bundled YOLO26n-OBB detector distinguishes intact DBPE (class 1, cyan) and a debrominated appearance (class 2, orange). Free Br is background. A session model can locate targets. Assessment uses a compatible two-class session model or the bundled detector. Each record identifies the model and weights. Archived 256 × 256 scans are supported for offline review.

The software aligns the post-scan to the same pre-scan and pairs molecules by location. A class transition counts as a change. Rotation alone does not. Target and neighboring molecules receive separate assessments. Ambiguous pairing or insufficient visibility yields an uncertain result. STM appearance alone cannot establish bond cleavage.

The target has a heavier outline. Dashed boxes are excluded. At least 90% of a comparable box must lie in the common field. Both points 5% inward from the ends must be visible, and both ends and the middle must each contain a majority of valid pixels.

## Quantum corral

1. **Sample scan** acquires a 100 × 100 nm overview and scans the first recommended 20 × 20 nm cell. Use **Scan selected cells** for additional cells. A direct cell scan must fit inside the current overview. Reacquire the overview after reconnecting or coarse motion.
2. **Label and train** accepts scanned cells and archived originals. A session model can suggest boxes. Without one, use the built-in detector for class 1 suggestions. These suggestions preserve manual labels and cannot authorize pickup.
3. In **Removal plan**, click neighboring molecules to keep, then click the first again to close the boundary. The plan prioritizes interior molecules near the center and chooses the inward end. Yellow pickup sites must be inside the target and the corral, clear of other molecules.
4. Check **Settings → Tip cleaning** before selecting **Recipe verified**. Each pickup is followed by routine cleaning on bare gold. Pickup and cleaning share a setpoint and feedback-off hold time. Extra cleaning after two double-tip detections is off by default and limited to once per cycle.
5. The rescan uses normalized cross-correlation with the pre-action frame, excluding bad lines. Exterior patches and bidirectional local matching help distinguish large shifts from the repeating lattice. A partly clipped corral or a shift over 25 px can trigger one recentering per cleaning cycle. The full field must fit in the overview.
6. A fresh frame must cover the corral and confirm at least 80% of its boundary after recentering. A localization frame or an exact duplicate cannot authorize pickup. The depth sequence restarts after recentering or extra cleaning. Depth increases only when the local height profile and rescan both support the same molecule and end remaining in place. The cumulative limit is five attempts per molecule.
7. Completion requires all boundary molecules and the entire interior to be visible in one frame, with no remaining interior detection. Unresolved location, missing clearance or exhausted retries pauses the run. Check **Progress** or **Run history**. Rebuild previous plans after model or setting changes.

Bare-gold sites exclude assemblies, bad lines, work areas and previous sites. After recentering, both original and drift-adjusted positions must pass. Spacing starts at 10 nm and can fall to 7, 5 and 3 nm. The run pauses if no site qualifies.

## Image quality

All fields are checked for scan-line artifacts. **Double tip (20 nm)** runs only when both dimensions are 20 ± 0.01 nm. It uses a fine-tuned DINOv3 ConvNeXt backbone with grayscale and local-contrast views, each in four orientations. The model input is leveled and resized separately. Raw Z data and physical coordinates are preserved.

**Relaxed** is the default. **Strict** uses a second model trained with stricter labels. Both flag scores above 0.5. Scores are not calibrated probabilities. A single flag requests a rescan. A persistent double-tip finding needs two independent, consecutive positive frames from the same field, sequence and model. A repeated frame or a scan-line artifact alone cannot trigger extra cleaning. Standalone scans never clean the tip.

Offline scoring accepts a floating-point Z array in NPZ format or a ZIP of such files. Each image needs a matching JSON file describing the field, and at least 96 pixels per axis. Use `--assume-20nm` only if metadata is absent and the field is independently known. Choose a new CSV path for each run.

```bat
python -m sitetune_stm.ai.double_tip "scans.zip" --profile relaxed -o "relaxed.csv"
python -m sitetune_stm.ai.double_tip "scans.zip" --profile strict -o "strict.csv"
```

The legacy texture classifier remains available for offline comparisons with `--weights assets/double_tip.npz`. The legacy `sitetune_stm.ai.train_double_tip` command fits texture weights from a labeled ZIP. It does not update the neural models.
