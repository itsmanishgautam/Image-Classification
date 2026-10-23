### Task 1 - Deep Learning (ImageNet-pretrained EfficientNet-B0)

## Context and Motivation

Training a large, general-purpose neural network from scratch can require enormous amounts of data, computing infrastructure, engineering effort, and repeated experimentation. At sufficiently large scales, this may involve thousands of specialized GPUs and substantial financial cost.

A common practical workflow is to start with a pretrained model and adapt it to a new problem. This approach is known as **transfer learning**. Rather than recreating a representation that has already been learned, we reuse an existing model and adapt it to a specific task.

In this assignment, we use **ImageNet-pretrained EfficientNet-B0** and the **Pascal VOC 2007 dataset** to perform binary image classification. The objective is to predict whether a person is present in an image.

EfficientNet-B0 originally contains a visual feature extractor and a classifier trained to distinguish among 1,000 ImageNet categories. We remove the original classifier, retain the pretrained visual representation, and attach a custom binary-classification head.

Initially, the pretrained backbone remains frozen, allowing only the new classification head to learn. Later, we partially unfreeze the backbone to investigate fine-tuning.

The main objective is to investigate how activation functions, learning rates, optimizers, regularization, and fine-tuning affect training behavior and generalization. Obtaining the highest possible accuracy is not the sole goal; experimental design and interpretation are equally important.

## Required Setup

- Use ImageNet-pretrained EfficientNet-B0.
- Use Pascal VOC 2007 for the person-present/person-absent classification task.
- Replace the original classifier with a custom binary-classification head containing at least one hidden layer and a nonlinear activation.
- Initially freeze the pretrained backbone.
- Use binary cross-entropy for the classification task.
- Use `BCEWithLogitsLoss` with one output logit for numerical stability.
- Optionally cache frozen-backbone representations to improve computational efficiency.

# 1. Experimental Investigation

Conduct controlled experiments using the same prediction task and pretrained model. For each experiment, define the research question, experimental design, measurements, results, and interpretation.

Avoid changing several major variables simultaneously unless the experimental question specifically requires it.

## 1.1 Hidden Activation Functions

Investigate how the hidden-layer activation function affects training.

Compare multiple activation functions discussed in class, such as:

- ReLU
- Leaky ReLU
- GELU
- SiLU
- Sigmoid, when useful as a comparison

The analysis should go beyond final classification performance.

Consider measurements that reveal differences in:

- Gradient flow
- Saturation
- Inactive units
- Training speed
- Training stability

**Research question:** How does changing the hidden activation affect gradient behavior and training behavior?

Do not assume that a newer or smoother activation must perform better.

## 1.2 Learning Rate

Design an experiment demonstrating the effect of learning-rate choice.

- Compare sufficiently different learning-rate values.
- Keep other major experimental variables controlled.
- Examine training and validation loss curves.
- Investigate convergence speed and stability.
- Examine update behavior or instability where possible.

**Research question:** What happens when the learning rate is too small or too large, and how does the learning rate affect convergence?

## 1.3 Optimizers

Compare the following optimizers:

- Momentum
- RMSProp
- Adam

Plain SGD may also be included as a reference.

Investigate more than final accuracy. Compare training trajectories, convergence, stability, and parameter updates where possible.

Relate observations to the mechanisms discussed in class:

- Accumulated gradient direction
- Squared-gradient history
- Adaptive scaling
- Parameter-update magnitude

**Research question:** How do Momentum, RMSProp, and Adam produce different training trajectories, and why?

## 1.4 Regularization and Generalization

Choose **two** of the following techniques to investigate:

- L2 regularization
- Dropout
- Data augmentation

Design experiments that examine both training and validation behavior.

Consider:

- Whether the technique reduces overfitting
- How it changes the gap between training and validation performance
- Whether increasing its strength eventually hurts performance
- Whether improved training performance necessarily improves validation performance

Additional regularization techniques may be investigated if desired.

Use early stopping based on validation performance where appropriate.

## 1.5 Frozen Representation Versus Fine-Tuning

After completing experiments with the frozen pretrained backbone, partially unfreeze EfficientNet-B0 and fine-tune an appropriate portion of the network.

Compare fine-tuning against training only the custom classification head.

Investigate:

- Predictive performance
- Training behavior
- Overfitting
- Computational cost
- Number of trainable parameters

Explain why a pretrained model may already provide useful representations before any of its original parameters are updated.

### Possible Measurements

Depending on the experiment, measurements may include:

- Training loss
- Validation loss
- Accuracy
- Precision
- Recall
- F1-score
- Gradient norms
- Parameter-update norms
- Weight norms
- Activation statistics
- Training time

Inspect internal network quantities when they help answer the experimental question.

### Dataset Usage Rules

- **Training set:** Fit model parameters.
- **Validation set:** Select configurations, compare models, and perform early stopping.
- **Test set:** Use only for final evaluation of the selected model.

# 2. Final Model and Test Evaluation

Based on the experimental evidence, select a final model configuration and explain why it was chosen.

The selection should be supported by the combined experimental results rather than simply choosing whichever individual run achieved the highest validation score.

Evaluate the selected model on the held-out test set.

Report the following binary-classification metrics:

- Test loss
- Accuracy
- Precision
- Recall
- F1-score

Present the results in a table and briefly interpret the model's performance on unseen data.

# 3. Final Synthesis

Conclude the report by answering the following questions:

1. Across the experiments, did design choices that improved training loss also improve validation performance? Provide specific evidence.
2. Which design choices had the largest effect?
3. Which design choices had less effect than expected?
4. Which results were surprising?
5. What do the experiments suggest about the difference between optimization and generalization?

All conclusions must be based on the evidence collected during the experiments.

# Deliverables

## A. Code

Submit a reproducible Jupyter notebook or Python program containing:

- Dataset preparation
- Loading the pretrained model
- Creation of the custom classification head
- Training and evaluation code
- Code used to conduct the experiments

The experimental code should make it reasonably easy to change configurations without rewriting the training pipeline.

## B. Experimental Report

For each investigation, include:

- Research question or hypothesis
- Experimental design
- Results
- Interpretation

Include plots and tables where appropriate.

# Grading Emphasis

The assignment will be evaluated primarily on:

- Quality of experimental design
- Appropriate use of controls
- Connection between observations and concepts from class
- Quality of interpretation
- Reproducibility
- Clarity of presentation

Model accuracy alone will not determine the grade. A carefully designed experiment that produces an unexpected result is more valuable than an uncontrolled experiment that happens to achieve higher accuracy.

# Tools and Technologies

Python with PyTorch and TorchVision may be used.

Useful components include:

- `torchvision.models.efficientnet_b0`
- `EfficientNet_B0_Weights`
- `torchvision.datasets.VOCDetection`
- `torch.nn` for classification heads and loss functions
- `torch.optim` for SGD/Momentum, RMSProp, and Adam
- `matplotlib` for plots
- `pandas` for organizing results
- `scikit-learn` for evaluation metrics

The assignment may be completed in Jupyter, Google Colab, or another Python environment with access to PyTorch.

## Binary Classification Details

Use **one output logit** with `BCEWithLogitsLoss`.

Conceptually, this corresponds to a sigmoid output followed by binary cross-entropy. PyTorch combines these operations for numerical stability.

Softmax is not needed for this one-logit binary-classification formulation.

Consult the PyTorch and TorchVision documentation as needed.

# Use of AI Tools

Generative AI tools are permitted for tasks such as:

- Learning unfamiliar PyTorch APIs
- Generating or debugging code
- Explaining error messages
- Suggesting experimental organization
- Producing plotting or data-processing code
- Brainstorming experimental approaches

However, the student remains responsible for the intellectual work of the assignment and must be able to explain and justify:

- Why each experiment was designed as it was
- Why particular values or comparisons were selected
- What measurements were chosen and why
- What the results show
- Which conclusions are and are not supported by the evidence

## AI Use Statement

Include a short AI Use Statement with the submission describing which AI tools were used and their main purposes. It is not necessary to document every minor interaction, but substantial assistance with coding, experimental design, analysis, or writing should be disclosed.

All code, analysis, and claims produced with AI assistance must be verified by the student.
