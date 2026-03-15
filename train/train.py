import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import evaluate
import argparse
import torch
from typing import Optional
from sklearn.utils.class_weight import compute_class_weight
import torch.nn as nn


def infer_label_mapping(ds):
    labels = sorted(list(set(ds['train']['label'])))
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {v: k for k, v in label2id.items()}
    return label2id, id2label


def preprocess(tokenizer, examples, label2id, max_length=128):
    toks = tokenizer(examples['text'], truncation=True, padding='max_length', max_length=max_length)
    toks['labels'] = [label2id[l] for l in examples['label']]
    return toks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='oliverguhr/german-sentiment-bert')
    parser.add_argument('--train-csv', default='/data/train.csv')
    parser.add_argument('--valid-csv', default='/data/valid.csv')
    parser.add_argument('--output-dir', default='/outputs/finetuned')
    parser.add_argument('--labels-file', default=None, help='Optional path to a labels.txt (one label per line) to define label order')
    parser.add_argument('--save-labels', action='store_true', help='Save inferred labels.txt to the output dir')
    parser.add_argument('--class-weighting', action='store_true', help='Use class weighting in the loss based on training label frequencies')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=128)
    args = parser.parse_args()

    data_files = {}
    if os.path.exists(args.train_csv):
        data_files['train'] = args.train_csv
    else:
        raise SystemExit(f"Train file not found: {args.train_csv}")
    if os.path.exists(args.valid_csv):
        data_files['validation'] = args.valid_csv

    ds = load_dataset('csv', data_files=data_files)

    # Determine label mapping: from provided labels-file or infer from data
    if args.labels_file and os.path.exists(args.labels_file):
        with open(args.labels_file, 'r', encoding='utf-8') as f:
            labels = [l.strip() for l in f if l.strip()]
        label2id = {l: i for i, l in enumerate(labels)}
        id2label = {v: k for k, v in label2id.items()}
    else:
        label2id, id2label = infer_label_mapping(ds)
        labels = [id2label[i] for i in range(len(id2label))]

    num_labels = len(label2id)
    print('Label mapping:', label2id)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    def _pre(examples):
        return preprocess(tokenizer, examples, label2id, max_length=args.max_length)

    ds = ds.map(_pre, batched=True)
    ds.set_format(type='torch', columns=['input_ids','attention_mask','labels'])

    # Allow loading a pretrained checkpoint with a different classification head size
    # so we can reinitialize the head to match `num_labels` without raising an error.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Optionally compute class weights from training data
    weight_tensor: Optional[torch.Tensor] = None
    if args.class_weighting:
        # collect label ids for training set
        train_labels = [label2id[l] for l in ds['train']['label']]
        classes = np.arange(num_labels)
        cw = compute_class_weight('balanced', classes=classes, y=np.array(train_labels))
        weight_tensor = torch.tensor(cw, dtype=torch.float)
        print('Computed class weights:', cw)

    metric = evaluate.load('accuracy')
    def compute_metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        return metric.compute(predictions=preds, references=p.label_ids)

    # Build TrainingArguments with a compatibility fallback for older transformers versions
    training_kwargs = dict(
        output_dir=args.output_dir,
        evaluation_strategy='epoch',
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size*2),
        num_train_epochs=args.epochs,
        save_strategy='epoch',
        logging_steps=50,
        load_best_model_at_end=True,
        fp16=True
    )

    try:
        training_args = TrainingArguments(**training_kwargs)
    except TypeError:
        # Fallback for older transformers: remove possibly-unsupported keys and retry.
        # `evaluation_strategy` is not supported, and `evaluate_during_training` isn't either.
        # Evaluation is enabled by default when `eval_dataset` is passed to the Trainer.
        training_kwargs.pop('evaluation_strategy', None)
        
        # `load_best_model_at_end` requires `evaluation_strategy`, so remove it too.
        training_kwargs.pop('load_best_model_at_end', None)

        # Retry with the modified kwargs.
        try:
            training_args = TrainingArguments(**training_kwargs)
        except TypeError:
            # If it still fails, it might be due to `save_strategy`.
            training_kwargs.pop('save_strategy', None)
            training_args = TrainingArguments(**training_kwargs)

    # If class weighting is requested, use a custom Trainer to apply weights in loss
    if weight_tensor is not None:
        class WeightedTrainer(Trainer):
            def __init__(self, *args, weight=None, **kwargs):
                super().__init__(*args, **kwargs)
                self.weight = weight

            def compute_loss(self, model, inputs, return_outputs=False):
                labels = inputs.get('labels')
                outputs = model(**{k: v for k, v in inputs.items() if k != 'labels'})
                logits = outputs.logits
                loss_fct = nn.CrossEntropyLoss(weight=self.weight.to(model.device))
                loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
                return (loss, outputs) if return_outputs else loss

        trainer = WeightedTrainer(
            model=model,
            args=training_args,
            train_dataset=ds['train'],
            eval_dataset=ds.get('validation', None),
            compute_metrics=compute_metrics,
            weight=weight_tensor
        )
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=ds['train'],
            eval_dataset=ds.get('validation', None),
            compute_metrics=compute_metrics
        )

    trainer.train()
    trainer.save_model(args.output_dir)
    # Optionally save labels.txt in the output dir for reproducibility
    if args.save_labels:
        os.makedirs(args.output_dir, exist_ok=True)
        labels_path = os.path.join(args.output_dir, 'labels.txt')
        with open(labels_path, 'w', encoding='utf-8') as f:
            for l in labels:
                f.write(l + '\n')
        print('Saved labels to', labels_path)
    print('Model saved to', args.output_dir)


if __name__ == '__main__':
    main()
