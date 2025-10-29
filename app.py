import gradio as gr
from diffusers import StableDiffusionPipeline
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Use smaller SD model to avoid memory errors
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    safety_checker=None
).to(DEVICE)

def generate_image(prompt, steps, guidance, neg_prompt, style, upscale):
    style_dict = {
        "Ultra-HD": "ultra detailed, crisp, photorealistic, symmetrical, trending on ArtStation",
        "Cyberpunk": "cyberpunk, neon lights, futuristic cityscape, high contrast, vaporwave",
        "Anime": "anime style, vibrant colors, smooth lines, cinematic lighting",
        "Epic Fantasy": "epic fantasy, majestic, intricate details, golden hour, storybook illustration",
        "None": ""
    }
    style_str = style_dict.get(style, "")

    # Avoid resolution or batch size keywords in prompt
    enhanced_prompt = f"{prompt}, {style_str}"
    neg_str = neg_prompt if neg_prompt else "blurry, deformed, distorted, lowres, mutated, extra limbs, watermark"

    image = pipe(
        enhanced_prompt,
        negative_prompt=neg_str,
        num_inference_steps=steps,
        guidance_scale=guidance
    ).images[0]

    return image

css = """
body, .gradio-container { width: 100vw !important; height: 100vh !important; margin: 0 !important; }
footer, .footer, #footer { display: none !important; }
#title, #subtitle { text-align: left !important; margin-left: 32px; }
#main-row { height: 70vh !important; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=css, title="Memory-Friendly AI Image Generator") as demo:
    gr.HTML("<h1 id='title'>AI Image Generator (Memory Friendly)</h1>")
    gr.HTML("<p id='subtitle'>Optimized to run on normal machines without memory errors</p>")

    with gr.Row(elem_id="main-row"):
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Your Creative Prompt",
                placeholder="A majestic dragon soaring over a mystical forest",
                lines=3,
                max_lines=5
            )
            style = gr.Dropdown(
                choices=["Ultra-HD", "Cyberpunk", "Anime", "Epic Fantasy", "None"],
                label="Art Style",
                value="None"
            )
            neg_prompt = gr.Textbox(
                label="Negative prompt (optional)",
                placeholder="Things to avoid in the image, e.g. blurry, deformed, lowres"
            )
            with gr.Row():
                steps = gr.Slider(20, 50, value=30, step=5, label="Inference Steps (lower to reduce memory)")
                guidance = gr.Slider(5, 15, value=7.5, step=0.5, label="Guidance Scale")

            generate_btn = gr.Button("Generate Image", elem_classes="generate-btn", size="lg")
        with gr.Column(scale=2):
            img = gr.Image(
                label="Final Result",
                type="pil",
                height=512,
                show_download_button=True
            )
    gr.HTML("<h3 style='text-align: left; margin-top: 2em; margin-left: 32px;'>Example Prompts</h3>")
    with gr.Row():
        examples = [
            ["A futuristic sports car drifting on a neon-lit street, rain reflections"],
            ["A serene mountain lake at sunset, photorealistic, peaceful mood"],
            ["A magical steampunk cityscape in the clouds, epic fantasy"],
            ["A close-up anime portrait of a mysterious girl, studio light"]
        ]
        for example in examples:
            ex_btn = gr.Button(f"{example[0][:40]}...", size="sm")
            ex_btn.click(lambda x=example[0]: x, outputs=prompt)

    generate_btn.click(
        generate_image,
        inputs=[prompt, steps, guidance, neg_prompt, style, gr.Checkbox(label="Upscale image (coming soon)", value=False)],
        outputs=img
    )

if __name__ == "__main__":
    demo.launch()
