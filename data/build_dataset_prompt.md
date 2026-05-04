# Prompt: Generate 200 (Messy → Clean) SD Prompt Pairs

Generate 200 training examples for a prompt-rewriting model. Each example is a JSON object with two fields:

- **`messy`**: Simulates a real user's rough, unstructured image description. Vary the style:
  - Casual, conversational, fragmented
  - Mix of Chinese + English
  - Missing details, vague, rambling
  - Typos, shorthand, emoji
  - Pure Chinese, pure English, or code-switching
- **`clean`**: A concise, high-quality English Stable Diffusion prompt (1-2 sentences) that captures the user's intent. Include appropriate style keywords: highly detailed, cinematic lighting, 8k, photorealistic, trending on artstation, etc.

## Distribution

Cover these categories roughly evenly (~33-34 per category):

1. **Animals/Pets** — cats, dogs, birds, wildlife
2. **Landscapes/Nature** — mountains, ocean, forests, seasons, weather
3. **Urban/Architecture** — cities, streets, buildings, interiors
4. **Characters/People** — portraits, professions, emotions, outfits
5. **Objects/Still Life** — food, flowers, products, vehicles
6. **Fantasy/Art Styles** — anime, oil painting, cyberpunk, surreal

## Output format

Return EXACTLY 200 JSON objects in a JSON array, no commentary:

```json
[
  {"messy": "那个...想要一张猫的照片 在窗边 有阳光 温暖的感觉", "clean": "a cat sitting on a windowsill, warm golden sunlight streaming through the window, cozy atmosphere, soft bokeh background, highly detailed, 8k"},
  {"messy": "cyberpunk city raining neon lights everywhere 那种未来感", "clean": "a futuristic cyberpunk city street in heavy rain, vibrant neon signs reflecting on wet pavement, moody cinematic lighting, highly detailed"},
  ...198 more
]
```

## Rules

- Every `messy` must feel like a real user typed it — never formulaic
- Every `clean` must be a valid SD prompt that would produce a good image
- No two `messy` entries should be too similar
- Mix prompt lengths: some short (3-5 words messy), some long (15+ words messy)
- Include a few "hopeless" inputs: extremely vague, contradictory, or nonsensical
