import torch
from torchvision import transforms
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# Load pre-trained model and processor
model_name = "nlpconnect/vit-gpt2-image-captioning"
model = VisionEncoderDecoderModel.from_pretrained(model_name)
feature_extractor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Synthetic image data (replace with actual image loading if needed)
# Create a dummy image (white square)
def create_dummy_image(size=(224, 224)):
    img = Image.new('RGB', size, color='white')
    return img

image = create_dummy_image()

# Prepare image for the model
if isinstance(image, Image.Image):
    image = feature_extractor(images=image, return_tensors="pt").pixel_values.to(device)
else:
    image = transform(image).unsqueeze(0).to(device)

# Generate caption
def generate_caption(image, model, tokenizer, max_length=30):
    model.eval()
    with torch.no_grad():
        caption_ids = model.generate(image, max_length=max_length)
    caption_text = tokenizer.batch_decode(caption_ids, skip_special_tokens=True)[0]
    return caption_text

# Generate and print the caption
caption = generate_caption(image, model, tokenizer)
print("Generated Caption:", caption)