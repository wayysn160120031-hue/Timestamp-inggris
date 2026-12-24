import json
import whisperx

audio = whisperx.load_audio("serigala Inggris.wav")

with open("narasi.txt", encoding="utf-8-sig") as f:
    teks = " ".join(f.read().split())
if not teks:
    raise SystemExit("narasi.txt kosong")

model, meta = whisperx.load_align_model(
    language_code="en",
    device="cpu",
)

segmen = [{"start": 0.0, "end": len(audio) / 16000, "text": teks}]
hasil = whisperx.align(segmen, model, meta, audio, "cpu")
kata = hasil["word_segments"]

with open("audio.json", "w", encoding="utf-8") as f:
    json.dump(kata, f, ensure_ascii=False, indent=2)

tanpa_waktu = [k["word"] for k in kata if "start" not in k]
print(f"Kata: {len(kata)}, tanpa timestamp: {len(tanpa_waktu)}")
if tanpa_waktu:
    print(tanpa_waktu)
