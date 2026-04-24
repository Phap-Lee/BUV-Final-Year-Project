import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from datasets import load_dataset
import evaluate
from tqdm import tqdm

def main():
    print("Loading Validation Dataset and Evaluation Metrics...")
    # Load the SQuAD validation split
    squad = load_dataset("squad", split="validation")
    
    # Initialize the metric calculators
    bleu_metric = evaluate.load("sacrebleu")
    rouge_metric = evaluate.load("rouge")
    bertscore_metric = evaluate.load("bertscore")

    print("Initializing Fine-Tuned T5-QG Model...")
    model_name = "valhalla/t5-small-qg-hl"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Move model to GPU if available for faster processing
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded onto {device.upper()}.")

    # Select a sample size for evaluation (100 is good for local testing)
    sample_size = 100
    test_samples = squad.select(range(sample_size))

    predictions = []
    references = []

    print(f"Starting batch generation for {sample_size} records...")
    
    for item in tqdm(test_samples, desc="Generating Questions"):
        context = item["context"]
        target_answer = item["answers"]["text"][0]
        actual_question = item["question"]
        
        # Inject the <hl> tokens exactly as we did in the FastAPI backend
        highlighted_context = context.replace(target_answer, f"<hl> {target_answer} <hl>", 1)
        input_text = f"generate question: {highlighted_context}"
        
        inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True).to(device)
        
        # Generate the question using beam search for higher quality
        outputs = model.generate(
            inputs, 
            max_length=50,
            num_beams=4,
            early_stopping=True
        )
        
        generated_q = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        predictions.append(generated_q)
        references.append([actual_question]) 
        # Note: sacrebleu expects references to be a list of lists

    print("\nCalculating Final Scores...")
    
    # Calculate BLEU-4
    bleu_results = bleu_metric.compute(predictions=predictions, references=references)
    
    # Calculate ROUGE-L
    rouge_results = rouge_metric.compute(predictions=predictions, references=references)
    
    # Calculate BERTScore (This will download a RoBERTa model in the background)
    bertscore_results = bertscore_metric.compute(predictions=predictions, references=references, lang="en")
    
    # Calculate the average BERTScore F1
    avg_bert_f1 = sum(bertscore_results['f1']) / len(bertscore_results['f1'])

    print("="*40)
    print("FINAL EVALUATION METRICS")
    print("="*40)
    print(f"BLEU Score:       {bleu_results['score'] / 100:.4f}") 
    # sacrebleu returns 0-100, we divide by 100 for the 0.0-1.0 academic format
    
    print(f"ROUGE-L Score:    {rouge_results['rougeL']:.4f}")
    
    print(f"BERTScore (F1):   {avg_bert_f1:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()