from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("Loading GPT-2 model...")

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

prompt = input("Enter a prompt: ")

inputs = tokenizer.encode(prompt, return_tensors="pt")

output = model.generate(
    inputs,
    max_length=100,
    temperature=0.7,
    do_sample=True,
    num_return_sequences=1
)

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)

print("\nGenerated Text:\n")
print(generated_text)