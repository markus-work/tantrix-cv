from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

# --- Config ---
img_path = "data1/0.jpg"   # path to your image
pred_path = "0.txt"        # YOLO prediction txt file
output_path = "pred_visualized_pil.jpg"

# --- Load image ---
img = Image.open(img_path).convert("RGB")
draw = ImageDraw.Draw(img)
w, h = img.size

# --- Try to load a font (fallback to default if unavailable) ---
try:
    font = ImageFont.truetype("arial.ttf", 14)
except:
    font = ImageFont.load_default()

# --- Draw boxes from prediction txt ---
for line in Path(pred_path).read_text().strip().splitlines():
    cls, xc, yc, ww, hh, conf = map(float, line.split())

    x1 = (xc - ww / 2) * w
    y1 = (yc - hh / 2) * h
    x2 = (xc + ww / 2) * w
    y2 = (yc + hh / 2) * h

    color = (0, 255, 0)
    label = f"{int(cls)} {conf*100:.2f}"

    # Draw rectangle
    draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=2)

    # Draw label text above the box
    text_size = draw.textbbox((x1, y1), label, font=font)
    text_w = text_size[2] - text_size[0]
    text_h = text_size[3] - text_size[1]
    draw.rectangle([(x1, y1 - text_h - 2), (x1 + text_w + 2, y1)], fill=color)
    draw.text((x1 + 1, y1 - text_h - 1), label, fill=(0, 0, 0), font=font)

# --- Save result ---
img.save(output_path)
print(f"✅ Saved annotated image to: {output_path}")
