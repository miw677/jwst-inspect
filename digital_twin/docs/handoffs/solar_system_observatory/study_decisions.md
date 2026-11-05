# Decisions

2026-09-17. Keep native readiness distinct from scientific acceptance. MCP success and first-frame capture do not validate long-horizon mission propagation, terrain fidelity or sky radiometry.
2026-09-17. Pin the CPU validation dependencies in requirements-validation.txt. Reproduction must use the versions recorded by the installed environment.
2026-09-17. Use NGA EGM96 with its published normalization constants and a stable full-degree recurrence. Independent SHTOOLS and analytic checks bound implementation error.
2026-09-17. Preserve source-null sky entries and use the official Gaia-to-Hipparcos crossmatch. Missing coordinates do not justify invented sky positions.
2026-09-17. Label constant-acceleration JWST burns as engineering reconstructions. Published timing and total impulse constrain the fitted direction without pretending to provide flight telemetry.
2026-09-17. Add a session-aware runtime heartbeat monitor. The prior native camera ownership defect left an update halt unobserved until inspection.
2026-09-17. Move native orbital propagation into a persistent CPU process. Installed-runtime parity tests preserve physical states while separating Python integration from the UI interpreter.
2026-09-17. Batch exact contiguous orbit segments into native viewport curves and cache unchanged projections. This retains the source trajectories and reduces measured Python overlay overhead without reducing scene fidelity.
2026-09-17. Require exposure compensation for the RTX background texture. The retained HDR diagnostic shows that the background bypasses camera aperture response.
2026-09-17. Use the official Gaia bulk spectra archive with retained originals and published MD5 verification. Range-resumable downloads recover truncated network transfers without silently accepting partial files.
2026-09-17. Integrate Gaia sampled spectra against the published CIE response and retain XYZ with conservative error bounds. Display gamut mapping preserves photopic flux and does not replace scientific tristimulus values.
2026-09-17. Adapt the attributed ERFA geometric motion formula to double-precision GPU evaluation. Full selected-catalog comparisons against ERFA validate this transformation separately from sky rendering.
2026-09-17. Author physical camera exposure attributes explicitly and compensate the background before tone mapping. Native radiometric patch tests establish the exposure response of the installed renderer.
2026-09-17. Preserve accepted asynchronous command results through the native connector envelope. A completed capture exposed the prior false Unknown error response.
2026-09-17. Report scheduler accounting independently from application exit status. Probe 6 reached its scheduler deadline during a save-stage quit prompt despite an application zero exit code; saved evidence survives but this is not a clean scheduler completion.
2026-09-17. Bind trajectory artifacts to the selected calendar year and their source hashes. Calendar actions complete only after the matching CPU-generated paths and physical state are applied.
2026-09-17. Keep missing stellar spectra explicit through empirical photometric estimates and held-out population errors. Every positioned catalog source remains represented, with measured and estimated values distinguished in metadata.
2026-09-17. Require native HDR stellar-field validation after integrating the GPU background. Kernel astrometry and neutral exposure calibration do not establish rendered astronomical alignment.
2026-09-17. Retain NOAA surface and EGM2008 geoid grids for WGS 84 terrain conversion. The original bed-elevation overview is not a valid high-fidelity Earth surface or ellipsoidal-height model.
2026-09-17. Keep native stellar-field validation failed while investigating renderer black clamping and denoiser bias. Neutral radiance patches and catalog-only captures retain the discrepancy without changing the acceptance limits.
2026-09-17. Transport owned cameras with their physical target or context origin and preserve manual takeover. Unchanged paused camera properties are not reauthored, avoiding unnecessary renderer invalidation.
2026-09-17. Pin rasterio, tqdm and pyshp for full-resolution terrain and shoreline processing. Retained install reports and independent coordinate tests identify the processing environment.
2026-09-17. Separate EGM2008 ocean surface from measured bathymetry and below-sea-level land using full GSHHG shoreline hierarchies. Historic coastline and ocean-material assumptions remain explicit.
2026-09-17. Prepare terrain textures and geometry off the Kit UI thread and preserve parent coverage while detail loads. Native LOD continuity and radiometric acceptance remain required.
2026-09-17. Disable the installed path-tracing radiance bias and denoiser for stellar-field validation. Probe 8 passes the original catalog flux and centroid limits across all retained fields; realtime faint radiance remains failed.
2026-09-17. Replace terrain height-range refinement with full-source interpolation-residual bounds. Native globe refinement queued excessive tiles; source-knot evaluation preserves all measured elevations while measuring the actual coarse approximation error.
2026-09-18. Rebase manual cameras using the configured floating-point position-error budget. Native navigation retains exact geometric sky inputs while allowing bounded GPU summation-order differences.
2026-09-18. Identify director widgets by action and label, and settle layout before native pointer input. The retained display-button matrix distinguishes real button activity from test-layout failures.
2026-09-18. Build source-derived Earth and Moon root coverage into the standalone stage and retain it during streaming initialization. Fine geometry may approximate the source interpolation more closely without inventing texture detail.
2026-09-18. Separate physical planet centers from system gravity monopoles using retained NAIF satellite kernels. Barycentric coordinates must not be presented as physical planet centers.
2026-09-18. Close Replicator orchestration and detach idle scientific annotators after each synchronized capture while retaining the writer and viewport product. Native pointer failures and matched renderer measurements demonstrated the lifecycle and idle-cost defects.
2026-09-18. Constrain endpoint penetration and body-core camera traversal against measured surfaces with numerical clearance and near-plane tolerances. Native extreme-zoom tests retain evidence while swept tangential terrain bounds remain an open requirement.

2026-09-18. Retain published operations events and distinguish identifiable reconstructed burns from unresolved momentum-unload signals. Force-model residuals must not be silently converted into fictional maneuvers.
2026-09-18. Route contextual tour chapters through the instrumented dispatcher with explicit camera ownership and terrain readiness. Native validation must precede navigation acceptance.
2026-09-18. Replace per-session named Enroot copies with task-lifetime containers and attempt locking after a launch exhausted root storage. Only closed containers created by this attempt were removed; the failed startup and cleanup evidence are retained.
2026-09-18. Move preset-camera interpolation around the selected body or reference origin after the native Earth surface approach entered the globe. Retain the failed tour and rerun it with the corrected camera path.
2026-09-18. Disable automatic extension reload during identified native sessions. A source edit interrupted the tour and mixed cached module versions; clean process launches now establish each source identity.
2026-09-18. Automatically close bounded native validation probes after their asynchronous checks finish. Probe 13 completed its tour but reached the scheduler limit during a conversation interruption; its exit record remains incomplete.
2026-09-18. Pin SunPy and its required requests version in the validation environment. Independent solar coordinate comparisons use retained observation metadata and the SPICE body frame, including source light-travel time.
2026-09-18. Build a time-labeled HMI relative-continuum map with source-resolution sampling and explicit unobserved regions. The reference surface is not a simultaneous broadband photosphere or a prediction of solar activity.
2026-09-18. Retain native realtime solar-radiometry failures and continue finite-emitter validation in path tracing. Disabling firefly controls did not recover full solar intensity or the directional limb law.
2026-09-18. Isolate CPU validation from system site packages and retain a full dependency lock, including a compatible Matplotlib wheel. The inherited installation mixed Python binary packages and failed plotting imports.
2026-09-18. Reject native calibration evidence when operator actions, camera navigation or physical snapshots change during a measurement. The interrupted mesh-light probe remains recorded separately and cannot be promoted to acceptance.
2026-09-18. Treat solar self-shadow suppression as a diagnostic until source-specific shadow exclusion preserves other occlusion. Planetary-distance irradiance passes only after disabling the faulty self-intersection path.
2026-09-18. Add source-backed continuous Earth and Moon camera routes with prefetched terrain and shared action reporting. Camera navigation remains independent of physical propagation and all failed or interrupted validation is retained.
2026-09-18. Compose streamed terrain off the live USD stage before one bulk insertion. Native authoring measurements identify per-tile mutation cost as a loading bottleneck; exact USD equivalence is required before measuring the optimization.
2026-09-18. Certify owned camera arcs against the measured surface envelope before applying straight-chord collision constraints. The full native tour exposed a false lunar collision after a renderer update gap; manual segment constraints remain active.
2026-09-18. Retain public NOAA-distributed ESA OC-CCI spectra and uncertainty at native global resolution. Ocean appearance requires water-leaving radiance in addition to a dielectric interface, and the reference composite must remain time-labeled.
2026-09-18. Validate the actual stdio MCP protocol with startup-pinned identity and reserved argument rejection. Native reconnect and stale-session tests passed without changing the paused physical state.
2026-09-18. Maximize only the native window belonging to the verified Isaac PID. Restored window geometry otherwise limits the visible application independently of render resolution.
2026-09-18. Vectorize annotation label candidates while preserving exact placement and tie order. Matched flyover diagnostics identify this CPU cost separately from renderer frame timing.
2026-09-18. Include orbital-plane precession in rotating-frame velocity and prepare its derivatives in the physics worker. Independent SPICE transforms and native queries verify the correction without changing physical propagation.
2026-09-18. Retain the full HSRS solar reference spectrum and convert standard-air observer wavelengths consistently before integration. Ocean RGB preparation preserves uncertainty and missing coverage while declaring spectral interpolation and angular-model limitations.
2026-09-18. Use complete monthly ocean spectra with an explicit NASA reference-imagery fallback where measurements are absent. Coverage remains a separate retained field and the director identifies the imagery epoch; no Earthdata credential is required.
2026-09-18. Build terrain with the native pinned USD runtime and explicitly create its destination parent before composition. The stricter installed USD version exposed a missing-parent assumption that the separate validation environment accepted.

2026-09-18. Select the default Earth flyover from source-derived sunlit coastal candidates. The previous subsolar open-ocean route obscured geographic context, while camera selection can improve education without altering exposure or measured surface appearance.

2026-09-18. Initialize new dynamics branches at the selected startup epoch and expose propagation age. Unrequested propagation from January accumulated unresolved maneuver-model errors before the first visible state; explicit earlier seeds remain available for reproducible accuracy experiments.
2026-09-18. Route preset cameras around finite body bounds before motion. A retained native lunar flyover departure crossed the Moon during a Sun-centred arc, requiring obstacle-aware routing with complete-interval clearance checks.
2026-09-18. Expose snapshot-synchronized spacecraft force decomposition through the director and MCP. The independent diagnostic checks its sum against the owning orbital solver while keeping PhysX contact statistics and trajectory accuracy separate.

2026-09-18. Display NASA MEM mission-design paths at their original source epochs as separate viewport references. The Roman file covers a different period from the current transfer and supplies no covariance, so connecting or shifting it would misrepresent the source.
2026-09-18. Fit orbit context from full path bounds and the actual camera field of view. Native inspection showed that a fixed multiple of current target distance cropped the Roman design loop.

2026-09-18. Initialize earlier-date branches exactly at the requested epoch through the external worker and identify the displayed snapshot’s seed. This removes unrequested calendar propagation and synchronous branch initialization from the director.

2026-09-18. Add synchronized sequence recording with exact TDB cadence and verified same-session resume. Instantaneous capture and cross-session resume remain explicitly separate from time-integrated sensor exposure.
2026-09-18. Use an explicit normalized-coordinate SceneView aspect policy for path annotations. The maximized native window exposed vertical clipping under the inherited horizontal-preservation default.

2026-09-18. Scientific sequences retain an immutable camera, renderer and sky configuration and reject incompatible resume requests. Comparable frames require unchanged optics, exposure and radiometry.
2026-09-18. Reapply and verify photometric settings after the renderer’s first warm-up frame. Native readback showed startup initialization overwrote the earlier requested settings.
2026-09-18. Map annotations through the installed SceneView projection and verify native screenshot pixels after window resizing. An aspect-policy setting alone left the horizontal path coordinates compressed.
2026-09-18. Apply calendar paths and their physical snapshot together at year boundaries. UTC/TDB seeks and playback must not leave the director and annotations on a previous year.

2026-09-18. Disable automatic native-window maximization and raising, and separate initial window size from scientific render resolution. apmc5 requires development to leave the desktop usable.
2026-09-18. Reuse the live MCP session for supported stage and presentation edits, retaining explicit patch scripts. Process restarts are reserved for changes requiring them and clean reproduction rather than routine iteration.
2026-09-18. Restore NASA Earthdata acquisition to scope and document MODIS water-leaving reflectance with MERRA-2 surface winds. apmc5 superseded the earlier request to skip login, and ocean colour alone does not supply the specular reflection model.
2026-09-18. Store explicitly authorized Earthdata credentials only in private home files and verify both authentication modes against NASA granules. Ocean access succeeds; the GES DISC EULA requires the pending action-time confirmation before wind access.
2026-09-18. Complete NASA ocean and wind acquisition after both authentication modes pass GES DISC access. Preserve full NetCDF sources and their actual observation intervals before changing ocean appearance.
2026-09-18. Pin netCDF4 1.7.4 and its resolved dependencies in the CPU validation environment. NASA NetCDF4 products require a source-preserving reader beyond the existing NetCDF3 pipeline.
2026-09-18. Require an explicit single scheduler task for source validation. The initial srun inherited multiple tasks and performed duplicate validations; retain both receipts but count the source check once.
2026-09-18. Retain complete dated MERRA-2 wind grids behind a bounded source sampler with Earth-fixed vector interpolation. Unsupported dates fail rather than reusing a reference month as current weather, and native specular-material acceptance remains separate.
2026-09-18. Decode NASA coordinate range checks in double precision before converting time. Provider time valid_range attributes exceed their packed integer type; explicit checks preserve the original bounds without an overflowing mask cast.
2026-09-18. Preserve the original project request and ordered clarifications in docs/north_star.md, with OBS requirement identities in the consolidated protocol. Session and compaction recovery now reread the brief, frontdoor, protocol and latest log instead of relying on conversation memory.
2026-09-18. Replace the missing-verdict desktop dead end with automatic measured first-launch admission in the existing launcher. A bounded native allocation measures distinct CPU-affinity operating points without reducing scientific output settings; an accepted result may extend the same identified job without restarting Isaac.
2026-09-18. Separate runtime admission from complete scientific and smoothness acceptance. NO_GO keeps the bounded development session available with its evidence and cannot be rewritten as final-demo acceptance.
2026-09-18. Correct native MCP result-envelope handling and JSON tuple/list comparison through live preparation against the same session. Native integration exposed both defects after CPU checks; keep the failed receipts and add regression coverage without reopening the application.
2026-09-18. Distinguish delivered viewport frames from renderer identifiers. The native frame identifiers skip, so performance now counts documented frame-delivery callbacks and retains raw identifiers separately; revised native measurement remains pending.
2026-09-18. Preserve director activity during measurement and invalidate the matched profile when the camera or physical state changes. The interrupted native ladder remains evidence, with no throughput approval inferred from an incomplete run.
2026-09-18. Compose telescope adapters directly from the pinned reconstructed releases with explicit SI stage metadata. A hash-identical published Roman geometry file replaces its inherited private-build reference in memory without changing either release.
2026-09-18. Bind admission reuse to the actual camera and physical epoch and read CPU boundaries from the scheduler cgroup. A selected CPU subset is an operating point, not the resource grant for later measurements.
2026-09-18. Preserve the native process through explicit presentation-module refresh with retained source bytes and hashes. The orbital worker and stage are not replaced, and subsequent performance identity must include live source changes.
2026-09-18. Reject a utilization-approved point that regresses delivered throughput against a correctness-valid point. Whole-device activity can include other workloads and cannot certify this process; retain the original erroneous admission and record the correction.
2026-09-18. Route interactive camera changes during measurement to a deferred state. Normal operation remains available and an incomplete comparison never becomes an application failure or an approval.
2026-09-18. Synchronize the native camera controller with floating-origin changes while preserving active gesture and inertia state. Actual mouse input exposed stale local transforms that direct camera tests missed; undo and asynchronous pick frames require their own regression evidence.
2026-09-18. Bound swept terrain checks by conservative source-raster intervals and stop at the last certified safe point when a work budget is exhausted. A direct endpoint test cannot rule out crossing a measured ridge, and a bounded update must report uncertainty rather than let the camera tunnel.
2026-09-18. Require explicit --ntasks=1 plus a nonblocking output lease for conditional Roman preparation. The first CPU step repeated the earlier inherited multi-task failure; live job/step probes identified competing writers, job 5362 was cancelled, and its checkpoints were quarantined before a fresh single-task run.
2026-09-18. Preserve versioned camera-command provenance across in-process refresh, and distinguish idle undo caches from active gestures. Native integration showed that conflating them halted ordinary navigation.
2026-09-18. Select a successor scene only through a hash-bound native target-composition receipt and atomic private pointer, while reconnecting through the running session identity. A live session-layer asset update must not silently disappear at the next launch.
2026-09-18. Stop strict native pointer evidence on unrelated input and preserve the operator camera after interruption. Partial cases remain evidence for those cases only, not a full control-matrix pass.

2026-09-18. Move radiometric calibration into a separate headless Kit process after a second in-process Hydra context stalled the native renderer. Retain liveness and backtrace evidence, cancel only the identified stalled allocation, and recover one normal native window.

2026-09-18. Prioritize console-error elimination and session-bound alert monitoring before performance measurement. The displayed failures must be resolved and their actions reproduced before optimization resumes.
2026-09-18. The desktop uses explicit diagnostic launch while native errors are repaired. MCP console access and live debugging proceed without automatic profiling or a fabricated performance admission.

2026-09-18. Preserve startup vendor warnings with exact compatibility evidence instead of masking them or changing shared runtime binaries. Native Animation Graph generated-test metadata and PerfMonitor CPU-zero affinity defects remain qualified separately from the repaired terrain runtime faults.

2026-09-18. Default native launching to sustained authoring without mandatory GPU performance admission, following apmc5’s explicit clarification that the cited rule applies to training jobs. Preserve actual console and first-frame readiness, optional performance measurements and independent scientific acceptance.
2026-09-18. Persist the reconstructed telescope candidate through the maintained scene builder and a hash-bound private selection receipt. This closes the gap where session-layer target adoption disappeared at the next launch, without overwriting either published release.

2026-09-18. Center the approved observatory implementation on the VERITAS H Earth-launch, JWST inspection, Roman inspection and Earth-orbit-return mission while preserving OBS-00 through OBS-18. Native chapter evidence, sourced engineering assumptions and the actual application film now define the execution order.

2026-09-18. Preserve the supplied VERITAS H exterior in an immutable adapter and keep inferred mass, camera and nitrogen RCS assumptions separate from asset truth. The proximity model does not close the Earth-L2/inter-target/Earth-return propulsion design or native instrument acceptance.

2026-09-18. Native transport is owned by accepted physical snapshots, and MCP session replacement requires explicit process, stage and endpoint verification. Recorder holds and a persisted anchored console cursor preserve operator intent and continuous evidence without restarting Kit.

2026-09-18. Reject unpublished composite intervals explicitly while preserving the last accepted world and inspector state. Recovery drains both owners and never silently reseeds or retries an unsafe encounter.
2026-09-18. Use analytic perspective camera scaling and multiplicative native zoom about the center of interest. Far-to-near projection inversion and unit-dependent wheel gain caused astronomical navigation failures.
2026-09-18. Enable native Console Info activity without clearing history or disabling warnings. Button and MCP action outcomes must be visible inside the recorded application.
2026-09-18. Preserve calibrated SphereLight until the source-matched opaque HMI candidate passes full-radiance surface and independent irradiance gates. HMI remains an explicitly dated visible-contrast proxy.
2026-09-18. Repair mounted camera calibration explicitly and retain structured asynchronous completion metadata. Native capture exposed renderer exposure migration and an immutable-clock MCP serialization error.
2026-09-18. Bound commanded inspector angular velocity below the existing safety limit before torque allocation. The full survey trial triggered an angular-rate abort on retreat; the safety floor remains unchanged and the failed trial is retained.

2026-09-18. Scale inward and outward camera zoom using available surface clearance while retaining the existing swept-body guard. Center-distance gain produced repeated Sun boundary violations during manual navigation.
2026-09-18. Disable unavailable encounter and ocean-date controls using loaded runtime prerequisites and preserve duplicate encounter starts as idempotent requests. No active branch is replaced and no historical wind is silently relabeled as mission-date data.
2026-09-18. Audit actual Console counters separately from the retained MCP interval and traceback grouping. Earlier reporting of a quiet tail did not account for the visible error history.

2026-09-18. Verify composed VERITAS geometry against the immutable adapter before propagation controls and scientific acquisition, and preserve transform overrides before explicit restoration. Native mesh editing diverged from the accepted collision and sensor geometry despite unchanged solver state.
2026-09-18. Start with the native selection tool and expose an instrumented Navigation tool. Native object-transform commands changed vehicle geometry while solver state remained fixed; intentional editing remains available through the native toolbar and the command history does not identify an actor.

2026-09-18. Reuse a serialized native connection for MCP and CLI alert monitoring, requiring identity-verified reconnect after transport or ledger failure. Per-page connections obscured action feedback; unknown outcomes must never be automatically replayed.

2026-09-19. Exclude protected unrelated processes from the native launcher lock only with process-age or verified scheduler-membership evidence. The previous clean exit retained the lock on unrelated unreadable service environments and caused subsequent desktop launches to reconnect to a closed endpoint.
2026-09-19. Retain exact official JWST and Roman states at the common source boundary before solving a continuation. Fresh source availability does not supply a post-arrival Roman trajectory or establish mission feasibility.
2026-09-19. Pin source-validated mounted-camera calibration in the session layer before viewport activation. A fresh native sequence reproduced weaker root-layer exposure migration, while incoming calibration mismatches must still require explicit repair.
2026-09-19. Restore accepted-snapshot timeline ownership whenever Replicator releases its native steps. Native post-capture Play otherwise inherited automatic timeline advance and paused through a synthetic frame-step event.
2026-09-19. Use exact face-varying corner expansion only in the VERITAS composition layer. This preserves the supplied normals, geometry and materials while addressing mixed-interpolation translation warnings without altering the asset source.

2026-09-19. Isolate the native-film encoder from terminal Ctrl-C and preserve the interrupted recording failure beside full decode evidence. Normal recorder shutdown must finalize its owned encoder without signaling Isaac or rewriting historical results.

2026-09-19. Persist an ocean reference only after successful material application and validate its complete source identity before reuse. A fresh native session must retain the selected NASA provider and exact observation date rather than silently returning to a global prepared default.

2026-09-19. Verify an ongoing application recording against its pinned XID, never a new desktop-wide enumeration. An unrelated-window race stopped the encoder while Isaac continued; the repair receipt retains the interval before detection and the application-video gap.

2026-09-19. Enable primary-ray visibility on the existing calibrated finite solar source in the session layer and preserve its energy. The installed light default hid its rendered surface; photosphere radiometry remains a separate failed gate.
2026-09-19. Retain the dated Roman mass model and compatible manufacturer engine as a qualified engineering proxy, and solve physical feasibility before fuel minimization. Retire only demonstrably degenerate owned searches after preserving liveness, checkpoints and candidate traces; one crossing is not sustained L2 acceptance.
2026-09-19. Preserve minimized application state while native physics and MCP monitoring continue. A stopped or interrupted application clip remains partial footage and cannot establish the required continuous mission recording.

2026-09-19. Derive telescope sky views from published asset boresight registration and update those view methods in place while preserving active physics and the camera. Explicit ICRS views remain inertial; rendered sky, actual mission pointing and detector response are separate claims.

2026-09-19. Keep Roman sustained-orbit acceptance at five calendar years with a separate continuous independent replay. Accepted coasts and a failed boundary-constrained correction search do not establish maintained L2 motion, so repair the numerical search without relaxing thrust, duration or lifetime limits.

2026-09-19. Preserve the unsuccessful stationkeeping search and repair legal boundary directions in a new branch, reusing only verified unchanged-force pre-correction coasts. Physical firing, lifetime, fuel and full-horizon gates remain unchanged; independent replay binds controller policy and retained endpoint/resource consistency.

2026-09-19. Keep mounted camera transforms source-owned and require explicit repair after mismatch. Operator manipulator writes must verify camera ownership; session-layer protection preserves calibration without moving the physical vehicle or hiding the failed capture.

2026-09-19. Replace an uphill projected stationkeeping search direction with independently reviewed tangent and gradient alternatives while retaining every physical bound. Cached probe trajectories diagnose the numerical failure, and actual propagated improvement remains mandatory before any correction is accepted.

2026-09-19. Keep the sourced MICRO R3 transfer module as an unmounted candidate separate from proximity nitrogen and native engineering. Lifetime impulse, electrical energy and peak-power screens reject unsupported schedules while mounting, bus, thermal, attitude and mission compatibility remain open.

2026-09-19. Bind ocean calibration to the accepted observation selection and retain exact executed source bytes. Mutable latest pointers and edited diagnostic paths cannot establish NASA-specific scientific provenance; failed absolute radiometry stays failed without correction fitting.

2026-09-19. Keep native Physics Inspector within paused clean authoring checks and retain its complete temporary layer lifecycle. A changed anonymous layer or vendor authoring scene requires ownership evidence rather than a blanket scene-hash waiver or removal of unknown state.

2026-09-19. Preserve Physics Inspector authoring ownership through common transport prerequisites and reject physical actions until installed cleanup completes. Native paused regression and installed dispatcher evidence bind this behavior without changing solvers or automatically discarding edits.
2026-09-19. Record the large-inline scene-audit monitoring interruption and repair incremental response framing. The saved-cursor monitor resumed after the audit with the same native process; full artifacts remain retained, and future large diagnostics return paths rather than inline scene text.

2026-09-19. Limit recurrent visibility writes to the owned prim and preserve ancestors and siblings. The installed USD reproduction and native neutral-radiometry repeat show that MakeVisible altered unrelated scene visibility; verified method-only adoption preserves the physical scene owners.

2026-09-19. Keep the calibrated finite solar light camera-invisible after the matched native primary-visibility comparison failed distant illumination. Preserve the required visible photosphere as a separate unresolved acceptance gate, with no radiance correction factor or doubled emitter.

2026-09-19. Terminal encounter prerequisites are shared by Director, toolbar and MCP; explicit reset or stop is required before renewed advancement because a completed physical branch cannot be silently resumed.

2026-09-19. Continue the authorized native authoring allocation in the same process through a scheduler time-limit extension, without performance promotion or window changes. The retained authoring_extensions/e7084749491f43bea9b5873950ab35a9 receipt binds the administrative command to session a7538804bf1246b5b88ad343aeab11bb.

2026-09-19. Diagnose the failed Roman correction from retained local search models and test proposal ordering before another propagation. Preserve the existing accepted prefix, firing limits and scientific tolerances; do not extend the iteration count to conceal weak progress.

2026-09-19. Keep the mounted VERITAS transfer propagation as a separately initialized engineering branch with explicit free-attitude and power limits. Its component arc is evidence for coupled resource behavior, not an in-orbit retrofit, mission solution or native solver adoption.

2026-09-19. Suspend further native diagnostics after the scientific recorder trapped the main thread in an asynchronous-rendering settings transition. Preserve the failed monitor cursor and process stacks; repair the documented startup capture policy before any recovery launch, without treating the process being alive as a working connection.

2026-09-19. Select explicit synchronous startup rendering for the scientific recorder, following the retained installed-runtime configuration and official guidance. The verified stuck callback could not process termination; retain its complete incident and terminal exit, then perform one normal-window recovery launch instead of attempting another live renderer transition.

2026-09-19. Make the complete AI handoff the current front door while preserving the original request, both accepted scopes, historical failures and immutable evidence. Separate source, loaded runtime, component, native, scientific acceptance and publication so a successful component cannot replace the unfinished mission.

2026-09-19. Apply the final annotation palette, Main Focus VERITAS H, Title Case and universal help as presentation policy separate from force configuration. Preserve the original color request as historical evidence and require native source/preservation receipts before claiming loaded behavior.

2026-09-19. Revalidate only the independently accepted v2 trajectory dependency in a successor scene receipt and reconstruct maneuvers against exact runtime source/configuration. Preserve predecessor bytes and strict guards; add CPU maneuver validation before future native allocation instead of bypassing stale identity.

2026-09-19. Keep the documented Roman continuation failure and commanded-transfer component pass distinct from mission acceptance, leave the native window unmoved, and pause automatic follow-up for handoff. Startup camera fit and the complete mission/visual/publication backlog remain required.

2026-09-21. Keep the VERITAS visual successor independent of the active demo release and retain original geometry and engineering identities. Added exterior fittings and image-guided materials serve G1-08 without becoming unmeasured physical or sensor properties.

2026-09-21. Require matched native path-traced appearance, relocated dependency checks and a retained executed validation notebook before the Group 3 asset publication request. Black diagnostic captures remain failures and do not count as visual acceptance.

2026-09-21. Render the inspector through the project capture contract (programs.capture_suite under dtlib.renderstage and kitcontract) and retire the bespoke Isaac harness. Every failed path-traced probe had launched with 256 samples per iteration, the documented eight-bit wrap that returns all-zero annotators; the first capture through the contract returned valid colour on job 6179.

2026-09-21. Judge inspector colour on sun-facing depth-foreground pixels using the normals buffer, floor 0.5 of lit pixels nonzero at eight bits. A shadowed face may be black by physics; an unrendered buffer scores zero everywhere, and the measured rendered floor on diag_candidate02 was 0.89.

2026-09-21. Rebuild the VERITAS H exterior procedurally on a preserved engineering skeleton and publish it as G1-08 inspector_microsat_v2 with VERITAS H as the recorded reference design. The additive fastener candidate could not reach the reference detail, and Group 3 expects the G1-08 deliverable name.

2026-09-21. Run every inspector proof run, notebook execution and judgement inside a Slurm GPU allocation and put the array work on the granted device (CuPy). The owner directs it; the standard's CPU-partition clause is superseded for this tree and the deviation is recorded in the group decision log.

2026-09-21. Accept device-generated textures at a one-level eight-bit tolerance against the host generator. The matched benchmark measured a 12.61x speedup with at most one level of difference on under 0.0005 percent of pixels.

2026-09-21. Correction: the inspector notebook, judge and texture synthesis are data-parallel array work over per-view buffer sets and texture maps, so they run inside GPU allocations because the standard requires it, not as a deviation from it; the earlier wording is withdrawn.
2026-09-21. Depth-buffer path occlusion through the viewport capture path (D-335) and Director sections at measured explicit heights (D-336). The owner's findings on paths drawing through bodies and on clipped Director buttons are the reason; the geometric occluders and the stretched frames are gone.
2026-09-21. Upright roll to ecliptic north with Sun-tracking wing drives (D-337) and the rear arrays and floodlights of engineering v4 (D-338). The owner's two reference photographs and the requirement that the H stand upright with arrays facing the Sun like JWST and Roman; the surveys recorded under the ring roll are superseded and re-recorded.
2026-09-22. Telescopes follow their official ephemeris in dynamics mode (D-344), no fixed text on the live viewport (D-345), one-line tooltips (D-346), four Director scenes as film scripts (D-347), hydrazine 68 kg with a bounded leg line search (D-348). The owner's findings on the telescopes leaving L2, the viewport legend, tooltip length and the missing Reset, Demo Day and Inspect buttons.
2026-09-25. The Roman target composes the relocatable Roman v0.2 release instead of the withdrawn v0.1 (D-apmc5-094). Two v0.1 layers reached the geometry by absolute paths in the publisher's private scratch, so the headless consumer and a fresh extraction refused Roman for every other account; the adapter extracted from v0.2 is byte-identical to the scene of record's, so the published scene, surveys and film stand unchanged.
- 2026-09-25 D-apmc5-095 Prioritize the Demo Day VERITAS H launch and JWST/Roman inspection sequence for motion acceptance; broad planet navigation remains secondary following the owner correction.
