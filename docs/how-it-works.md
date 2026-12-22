# How it works

```
raw mic ─ pause gate ─ software AEC ─ WAV + diarizer + masks + ASR ─┐
                           ↑                                      ├─ turns ─ echo dedupe ─ S<n> slots ─ .txt + .jsonl
system ─ audiotee ──────────┴────── WAV + diarizer + masks + ASR ──┘
```

`--ear local|gradium` selects recognition and speaker attribution.
The default is local when MLX imports, otherwise Gradium.
Sources, recording, timestamps, naming, source health, mirroring and the transcript sink are shared.
The diagram shows the local ear; Gradium replaces the diarizer/ASR chain with cloud recognition and CPU phrase embeddings.

## Capture

The microphone always uses raw PortAudio (`sounddevice`) input, from the default device or `--mic DEV`, reopened after 5 s without data.
System audio comes from [audiotee](https://github.com/makeusabrew/audiotee), a Swift Core Audio process tap emitting 16 kHz mono s16le PCM.
Its supervisor retries exits, failed starts and 5 s stalls, with backoff capped at 30 s.
Both sources are padded to hold the wall clock when a device falls behind.

With both tracks enabled, `hark/aec.py` processes the pause-muted mic before WAV saving, diarization and ASR.
[LiveKit's AudioProcessingModule](https://docs.livekit.io/reference/python/livekit/rtc/apm.html) supplies WebRTC AEC3 on 10 ms, 16 kHz mono frames, with gain control and noise suppression disabled.
The system reference is never replayed or modified downstream.
A two-second mic buffer admits late reference frames; waveform correlation over a bounded ±1.5 s search removes coarse timeline offsets once per second; a mic leading the reference by more than 0.3 s is the call returning the room's own speech, and is not cancelled.
The system start anchor is expressed on the mic's sample clock; the reference is then fed 50 ms ahead of its estimated echo, before each mic frame.
AEC3 handles the remaining fine delay and clock drift.
Four seconds of history cover correlation; processing preserves mic sample count and index, including partial final frames.
Alignment changes appear in the log.
No device-wide voice processing, routing or output-volume changes are requested.
The [AEC measurements](aec.md) include double-talk failures; perfect echo separation or speech preservation isn't guaranteed.

A background watcher pauses the mic while a dictation app records.
Every 75 ms it reads CoreAudio's process-object list with `ctypes` and checks each process's input-capture flag and bundle ID.
It matches `aquavoice` and `aqua-voice` by default (Aqua Voice records through `aquavoice.macOSBridge`; the second covers its app processes) and ignores hark's own process.
`--pause-for` accepts comma-separated bundle-ID substrings; `--pause-for none` disables app detection.
`hark pause` and `hark resume` pause the mic by hand through a flag file the watcher also polls.
Each pause becomes a wall-clock mute interval: from 300 ms before it was detected to when it ends, plus 300 ms after a dictation app stops.
The mic gate holds the newest 300 ms of mic audio before passing it on, so an interval can still reach the first words captured before detection.
Samples are timed by when the device delivered them, not by their position in the padded track, because a mic can run up to a second behind that timeline after a stall.
Muted samples become zeros for both the ASR and the saved WAV, so the track keeps its length and timeline.
The original samples a manual pause zeroed go to `hark/held.py` with their index on the track's timeline, which keeps the speech among them on disk until `hark recover` replays it through a separate `--file` process or the session stops; a held span is contiguous on that timeline, and its wall-clock start is taken once, when it opens.
System and phone audio are neither delayed nor muted, and the lost-source watch reads the device's own signal, so a pause never looks like a lost mic.

Default live capture opens the mic and system audio when the audiotee path is an executable file on a supported macOS host.
Without that executable, hark warns and uses only the mic; it doesn't probe recording permissions.
Default capture serves all desktop meetings, including in-person meetings; `--phone` selects the socket input for mobile meetings.
Hidden `--call` is a compatibility alias for the default.
No device samples for 90 s marks a live track lost.
Digital silence counts as device samples; padding doesn't.
Recovery occurs when device samples resume, including zeros.
A one-time warning after 20 s of pure system silence is logged without a transcript marker.
Both ears diarize each track independently; no track has a fixed `me` speaker.
A voice captured by both tracks can receive two slots.
AEC suppresses loudspeaker leakage without merging speaker identities.
A small text stage drops a mic utterance only when its wall span overlaps a recent system utterance and its normalized words match, allowing minor spelling differences in long words.
Added or omitted words, semantic substitutions and short acknowledgments are retained.
Mic lines wait three seconds after finalization to allow either track to finish first; system lines are immediate, and the cache retains a minute of system utterances.
Completion skew beyond three seconds or differently segmented copies can escape deduplication.
Every drop is logged before speaker-slot allocation and voice matching; the saved WAV is unaffected.
Shutdown compares all final utterances together before releasing held mic lines.

For two-track capture, the main thread maps each `(track, ear-local slot)` to a session-wide `S<n>` before voice matching and transcript output.
Slots are allocated in order of first emitted utterance, including utterances flushed at shutdown, and remain stable for the session.
The local ear supports eight speakers per track, so a two-track session can use slots beyond `S8`; Gradium has no fixed slot cap.
This mapping doesn't merge identities across sources or change the diarizer's own slots.

## Local recognition and diarization

Both models are NVIDIA's, run in MLX via [mlx-audio](https://github.com/Blaizzy/mlx-audio)'s `SpeakerStreamingSession`, and combined the way NVIDIA's integration guide describes:

- **Nemotron-3-Diarization** (`mlx-community/Nemotron-3-Diarization`) comes from NVIDIA's streaming Sortformer line. For every 80 ms frame it gives each of up to 8 speakers a probability of speaking. With the default buffer it sees about 1.04 s of audio before committing.
- **Nemotron 3.5 streaming ASR** (`mlx-community/nemotron-3.5-asr-streaming-0.6b`) runs as one decoder per speaker. Each decoder hears only the frames the diarizer assigns to its speaker, so words come out already attributed. Nothing aligns words to speakers after the fact.

### Speaker masks

The mask is temporal, not a voice separator: a frame is either passed to a speaker's decoder or not. When two speakers hold the same frame (a backchannel under someone's sentence, or the overlapping edges of a turn), the mixed audio goes to both decoders and both transcribe the louder voice. The same words then appear on two lines.

hark therefore gives each frame only to its most probable speaker (`--speaker-mask exclusive`, the default). On AMI meeting-corpus recordings and Zoom calls this cut words copied into the wrong speaker's line by 7–25×, while word recall moved by under a point. `--speaker-mask shared` restores mlx-audio's behaviour, where every speaker above probability 0.5 hears the frame.

## Gradium recognition and speakers

Gradium receives base64-encoded s16le PCM in 1,280-sample frames: 80 ms at the source's 16 kHz rate.
The websocket uses `pcm_16000`, the `default` model, an `x-api-key` header and `en`, `fr` or `any` as its language.
The `ready` message reports the model's sample rate and frame size, not necessarily the submitted audio's rate; the input stays 16 kHz.
Audio leaves the host in this mode.

### Gating and the source clock

A frame whose RMS is at least `0.001` opens a speech request, including the preceding 320 ms of audio.
The speech burst includes an 800 ms silence tail, then flushes without ending its request.
Long silence is discarded rather than submitted.
A subsequent burst can share the same connection, with its own pre-roll.
This is an energy gate, not a semantic speech detector; sufficiently loud background noise passes it.
A request ends after 58 seconds of submitted audio, near 1,200 recognised characters, or 60 seconds of source-clock quiet.
The quiet deadline sends EOS and drains the decoder before the observed 120-second provider no-output timeout; no socket is held until the next speech.
The upload bound limits replay work and leaves decoder-tail headroom below an inferred 60-second billing unit.

Each request carries piecewise integer-sample mappings from its compressed cloud clock to the original track.
Projecting Gradium's `start_s` and `stop_s` through those mappings yields source-relative timestamps, including any silence PhoneSource padded or the gate discarded.
A word crossing a cloud join can have several disjoint source intervals; the omitted gap is not included in its embedding.
Overlapping intervals are unioned so each source sample counts once.
The source anchor turns those offsets into wall times.
The saved WAV stays on the full padded clock; it is not the shortened cloud stream.

### Live phrases

Gradium returns mostly word-sized `text` / `end_text` pairs, identified by `stream_id`.
Four seconds of unique recognised audio form a phrase; an eight-second source-wall span, an 800 ms gap, a speech-flush acknowledgement or the request's end closes it too.
The phrase's samples are concatenated from the raw track archive and embedded with the same CPU WeSpeaker model used for enrolled voices.
A confident enrolled identity, using the naming floor `0.55` and bank-candidate margin `0.21`, reuses its anchored slot before centroid comparison.
Confidently different identities cannot share a slot; weak or ambiguous claims do not anchor it.
Without a confident bank match, cosine similarity below `0.55` against every eligible running centroid creates a new `S<n>` slot; otherwise the closest receives the embedding.
Identity anchors affect slot reuse, not display names or manual-name precedence.
Centroids average unit-normalized embeddings, one vote per embedded phrase.
Less than four seconds of audio inherits the preceding speaker without changing its centroid.

Completed phrases are emitted while their request remains open, so a monologue does not wait for request rotation.
There is one speaker per phrase: a brief second speaker or overlapping speech can be absorbed into its dominant voice.
Speaker slots can fragment, and this does not provide the local ear's frame-level diarization.
Two-second windows fragment heavily in the AMI calibration; longer windows trade latency and short-turn mistakes for more stable voices.

A final `text` can arrive without `end_text` before EOS.
The next word's start supplies its end when available; a speech-flush acknowledgement or EOS instead infers the end from the real submitted audio duration, excluding transport padding.
The log marks inference, and a late end for an inferred flush tail is ignored.
A final word therefore need not wait for the next speech burst or request rotation.

### Recovery and resources

Startup validates authentication and releases its socket without submitting audio.
Each bounded request has a fresh connection and can contain multiple gated speech bursts.
A dropped connection retries with cancellable exponential backoff from 0.5 seconds to a 30-second ceiling for the meeting's duration, uploading only its uncommitted audio suffix.
Each retry has a zero-based provider clock mapped both to original request samples and to the source; the original mapping stays intact for queued accepted results.
Replay starts at the earliest known stream's finalized horizon or the all-stream flush commitment, whichever is later.
A shortened frame is padded for transport, but those padding samples never enter source intervals or embeddings.
A drop after all input is committed retires the request without replay, a retry socket or outage notices.
Startup failures permit capture after the first failure but remain quiet until speech actually waits.
Lost/back markers cover that waiting interval: the earliest unacknowledged source sample starts it, and the current capture horizon ends it when recognition resumes.
Finalized words are retained independently of successful EOS.
Unended reset text stays a bounded fallback hypothesis rather than advancing a committed horizon over undecoded audio.
A retry replaces its stream's hypothesis; recognition shutdown can finalize the retained text once.
Replay suppresses segments starting before the preceding attempt's accepted horizon, per text stream.
If the service changes its segmentation across that boundary, an overlapping continuation can be skipped; hark logs the suppression.

The backlog holds at most 120 seconds of audio, including the in-flight request.
When full during realtime capture, it omits further recognition with source-interval notices rather than stopping capture or WAV recording.
Non-realtime file input instead waits for capacity through recoverable outages; its final drain has a fixed 30-second budget.
A phone's link stalls and then delivers its audio late, so hark leaves a stalled link's gap open for 15 s instead of padding it.
Audio that then arrives faster than real time fills the gap; audio that resumes at real time means the gap is lost, and silence goes in before it.
Audio later than 15 s lands after the silence that stood in for it, and hark moves the later wall times back by the same amount, so each word keeps the time it was spoken.
Phone capture has a separate ten-minute sample-count bound, independent of relay packet size; admitted audio is drained to the WAV before a capture-overflow error surfaces.
The worker watches advancing ASR progress and cancellation while input, a flush or EOS is outstanding.
A flushed, idle connection can wait for the next speech burst; heartbeats without progress do not keep outstanding work alive.
Authentication failures are terminal and reach the shared lifecycle as `# gradium …`, a failed owned `meeting.json` and `# ended`.
Other provider/network failures remain degraded until recovery or shutdown.
Timestamp anomalies are clamped and logged, stray word ends are ignored, and unexpected EOS restarts the request rather than masquerading as authentication.
An embedding failure preserves the recognised text, keeps the previous speaker and disables clustering with a log warning.
The embedder is warmed before capture, with at most four ONNX CPU threads.

A private PCM16 archive in system temporary storage retains the full source clock for delayed recognition and voice matching, whether or not `--keep-audio` saves WAVs.
It stays open through independent final track flushes and closes at the end of the meeting.
A rolling source-clock buffer cannot cover old queued recognition across extended outages; the archive also supports naming, since WAVs are not saved by default.
The saved WAV is a separate, optional artifact.

The session log records submitted audio seconds, including replay, and credit balances when the metering endpoint responds.
A launcher-owned `meeting.json` exposes the latest balance and submitted seconds under `ear`.
Only live capture with `--launch`, or explicit output physically beneath the HARK home's `meetings/` directory, owns that record; standalone and file capture leave it untouched.
Metering failure does not stop a meeting; there is no automatic spending limit.
Balances can lag settled charges.
The [measured billing table](usage.md#gradium) fits rounding the service's audio-progress clock to 15-second units, including an observed 1.04-second decoder tail; this is not a published guarantee.
Sharing a gated socket through short quiet avoids both submitted silence and repeated short-request charges; quiet lasting 60 source seconds closes it before provider expiry.
The 58-second upload cap leaves two seconds of headroom below a 60-second unit, while the character cap bounds transcript size.

## Continuous voice

`--voice` uses local speaker-streaming models and an operator-owned external ear for finished text.
On desktop it captures the mic and, when available, system audio; `--voice --phone` uses the phone instead.
The system track is an AEC reference even while its transcription is paused, which is the default unless `--system-audio` is passed.
`VoiceTrack` uses `ultra_low` diarizer lookahead, a 5 s quiet threshold, about 200 raw words per run and a hard 75 s physical-run cap.
The external ear works beside the capture loop, so the raw preview, mute and route cuts stay current while it finishes a run.
A closed run's raw words stay in the preview until its finished line is written.
Quiet closure waits until enough streaming audio has committed to drain delayed words.
The external-ear PCM ring retains 90 s, independent of session length.
`--settings PATH` reloads `quiet_seconds` from the launcher's JSON on file changes; `--gap` overrides it.
Desktop voice uses the same AEC buffer and cross-track deduplication as meetings.
Every voice track uses `VoiceTrack`, and route changes cut both tracks.
`--external-ear` puts a `VoiceTrack` on every source of a meeting, after AEC and with the meeting's diarizer lookahead.
Runs close independently on each track; the echo deduper compares mic lines with the system track's.

One external call receives each bounded physical run, not each diarizer slot's overlapping audio.
The adapter is loaded from `HARK_VOICE_EAR` or `~/.hark/voice_ear.py`; its `create(language=None)` returns a mono 16 kHz PCM-to-text callable.
A word-edit alignment joins its final words to the local recognizer's original speaker/time anchors.
Substitutions retain the corresponding anchor; inserted words inherit a neighboring anchor.
Closing a physical run consumes all its delayed anchors, including timestamps beyond its audio endpoint.
Final words keep the ear's order even when diarizer anchor end times cross.
If no raw word exists, recovered text uses `S?` and acoustic-run times.
Failed or empty calls write the raw text once; errors reveal only their exception class.
No private service protocol or credential is part of hark.

The final transcript stays append-only.
`<stem>.partial` holds the user's raw pending words (mic or phone tracks, never system audio) for display only, with one line of words per slot, atomic mode-0600 replacement, and no rewrite when unchanged.
The CLI clears it while muted and on clean shutdown.
It never enters the transcript, JSONL or delivery triggers.

Before either model, a -50 dBFS RMS energy check examines 100 ms frames.
It keeps 300 ms of pre-roll and a three-second tail, then stops submitting idle audio.
Streaming speaker/decoder caches survive silence.
The models' input clock omits discarded idle spans; a bounded list of clock boundaries translates token starts and ends back to mic-relative seconds.
A token ending exactly at an omitted span uses the preceding segment, while one beginning there uses the resumed segment.
The rolling voice-matching buffer and any saved WAV retain the full mic clock.
A final drain also retains quiet sample offsets.
On sleep, voice places retained gap padding before resumed device audio and flushes the mic gate's held samples using their pre-sleep arrival clock.
A separate bounded wall-clock map anchors resumed tokens without moving words still buffered from before sleep; turns split across that boundary.

Voice preserves the manual pause flag across restarts.
Its Aqua-specific pause reader follows accepted dictation lifecycle events in Aqua's log, including log rotation, instead of relying on the bridge's input-open flag.
Unavailable state fails open with a warning, and an unmatched lease expires after 15 minutes, so stale detection can't mute continuous capture indefinitely.
The [usage guide](usage.md#continuous-voice) gives the privacy and timing limits.
Other app detection and meeting capture keep their CoreAudio path.

`uv run scripts/voice-bench.py --file speech.wav --seconds 3600` replays alternating speech and silence, recording CPU time, inference wall time, RSS, MLX allocations, pending tokens, clock boundaries and emission times once per source minute.
`--pattern speech|silence`, `--mode meeting|tuned|voice` and `--realtime` isolate workloads and the idle gate.
`--silence-seconds` sets a mixed replay's duty cycle; voice uses a constant external-ear stub and makes no network calls.
`--gpu` samples whole-device GPU occupancy through IORegistry; it includes other applications and isn't per-process power.
The script opens no microphone and prints no transcript text.

## Local turns

The decoders emit tokens; hark groups them into conversational turns, not pause-delimited fragments:

- brief silences keep a turn open
- a sustained reply from someone else (at least 0.8 s of speech) closes it
- when nobody takes over, `--gap` seconds of silence (3 by default) close it
- short backchannels ("mm-hm", "right") don't end another speaker's turn
- a monologue longer than 30 s is split at its longest late pause

Each speaker's turn closes independently, which is why lines from different speakers can land slightly out of order.

## Voice matching

Voice matching applies to anonymous slots (`S1`…) from either ear, including the mic in default live capture.
Enrolled voices (`hark enroll`, at least 5 s of audio) are [WeSpeaker](https://github.com/wenet-e2e/wespeaker) ResNet34 embeddings, run through ONNX Runtime.
For each diarized slot, hark collects the most recent 15 s of that slot's speech and embeds it once the slot has 5 s, then again after every further 20 s.
A slot claims a voice when the cosine similarity is at least 0.55 and leads the next enrolled voice by 0.21.
The 0.55 floor sits above the worst impostor clips seen in testing, which scored about 0.5.

An enrolled voice named `me` follows those same rules for mic slots, with no preferred slot or special threshold.
System-audio slots cannot automatically claim the display name `me` or take it away from a mic slot.
Their scores against `me` still count when checking ambiguity against other enrolled voices, so excluding the name doesn't make another voice easier to claim.
Phone and file naming retain their ordinary enrolled-bank behavior.
Gradium's identity anchors still receive the full bank on each track: anchor identity controls cluster reuse, independently of display-name eligibility.
Manual names retain precedence, including a manually assigned `me`.

A name belongs to one slot at a time. When several slots claim the same voice, the strongest gets it only if it leads every other claimant by the same 0.21 margin. If that winner isn't the current holder, hark hands the name over: it writes `# S1 = S1` for the old holder, then names the new one. Names a human sets are never touched, and never given to another slot.

## Evaluating local diarization

Two tools measure changes to the pipeline against real audio:

```bash
uv run python -m hark.replay AUDIO OUTDIR [--mask exclusive]
uv run scripts/diar_eval.py OUTDIR
```

`hark.replay` runs a file through the live pipeline (with the live default mask; `--mask default` gives mlx-audio's shared one, and `--start`/`--duration` cut a span) and dumps the diarizer's per-frame probabilities, every per-speaker token, and the resulting turns. `diar_eval.py` scores a dump: diarization error rate (DER), words duplicated across slots, and which words landed in a slot whose speaker didn't say them. The last one needs a reference: AMI word alignments (an `<meeting>.rttm` beside the audio, with `words/` and `corpusResources/`) or a Zoom `.transcript.vtt`.

Saved session audio (`<stem>.system.wav`) replays through the same path, so a real meeting where diarization went wrong becomes a test case.
