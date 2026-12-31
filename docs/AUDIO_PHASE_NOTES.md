# Audio & Language Phase Notes

## Lightweight TTS Reference — `small-tts`
- **Repository:** https://github.com/rockyfellr/small-tts *(note: double-check exact URL/mirror if private or renamed when starting the Audio phase)*
- **Saved note:** Entire text-to-speech generation is ~26 KB. Study its math / DSP synthesis approach when wiring audio and spoken coaching into the Sanctuary and Holofield brains.
- **Why it fits:** Keeps local CPU/VRAM overhead negligible on the RTX 3090 alongside Isaac Sim 6.3 and the 4 continuous `EmbodiedMarmoset3D` brains.

## Existing Sanctuary Audio Hooks
- **Egocentric binaural audio (`audio_ego`):** `sanctuary/discovery_physics.py` (`compute_audio_ego`, `emit_sound`) already models left/right panning, front/back sign, distance rolloff, and `-8 dB` cabin-wall attenuation across 4 bands (`troop_call`, `caregiver`, `mech_impact`, `water_wind`).
- **Vocalization events:** `sanctuary/usd_skel_driver.py` (`call_phee`, `call_trill`, `_record_call`, `recent_call_events`) already triggers synchronized jaw animation and sound events with monotonic `seq` IDs.
