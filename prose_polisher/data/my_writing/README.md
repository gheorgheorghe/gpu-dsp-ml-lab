# Drop Your Writing Samples Here

To customize the local prose polisher to your exact voice, add examples in either format:

1. **Paired `before -> after` rewrites (highest signal!):**
   Append lines directly to `../prose_pairs.jsonl`:
   ```json
   {"id": "my_example_01", "category": "intro", "before": "Dense AI draft paragraph...", "after": "How you actually write it in plain English.", "notes": "optional note"}
   ```

2. **Standalone writing samples (`.txt` or `.md` files in this folder):**
   Drop any blog posts, engineering notes, emails, or paragraphs you wrote yourself into this `data/my_writing/` directory. Then run:
   ```bash
   /gemini/gpu-dsp-ml-lab/.venv/bin/python /gemini/gpu-dsp-ml-lab/prose_polisher/build_dataset.py
   ```
   `build_dataset.py` will validate every paired example against `tech_voice_gate.py` and catalog your standalone writing samples into `data/style_exemplars.jsonl` so you can easily create synthetic "dense -> your clean voice" pairs or use them as few-shot prompts.
