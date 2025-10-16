# 🧾 **PyTorch Week 3 Comprehensive Learning Report**

**Author:** *Shafia Ameeruddin*  
**Program:** AI/ML Internship (PyTorch Implementation)  
**Week:** 3 — CNNs and Transformers  
**Framework:** PyTorch 2.7.1 | **Device:** CPU  

## 🏁 **Introduction**

The third week of this internship was dedicated to mastering **deep learning architectures** for both **vision** and **language/sequence** tasks using **PyTorch**.  
Two key models were implemented and analyzed:

1. **ResNet18** — a convolutional neural network for image classification on the CIFAR-10 dataset.  
2. **Transformer** — an attention-based encoder–decoder architecture for sequence-to-sequence tasks (string reversal).  

This week’s goal was not only to achieve high model performance but also to gain a **conceptual understanding** of how deep architectures learn and generalize, as well as to develop debugging and visualization skills through **Grad-CAM** and **attention heatmaps**.

## 🧩 **Part 1 — ResNet18: Image Classification**

### **Task Overview**

- **Dataset:** CIFAR-10 (60,000 32×32 RGB images, 10 classes)  
- **Architecture:** ResNet18 with residual blocks  
- **Optimizer:** Adam  
- **Loss Function:** CrossEntropyLoss  
- **Epochs:** 3  
- **Performance:** Validation Accuracy = **74.46 %**

### **Sources Consulted**

| Type | Reference | Purpose |
|:--|:--|:--|
| 📄 Research Paper | *“Deep Residual Learning for Image Recognition” — He et al., CVPR 2016* | Understanding skip connections and residual mapping. |
| 📘 PyTorch Docs | [torchvision.models.resnet18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) | Implementation details of ResNet18 layers. |
| 💻 Tutorial | Official PyTorch CIFAR-10 Example | Structure for data loading, training loops, and accuracy tracking. |
| 💬 Stack Overflow | Threads on “ModuleNotFoundError: No module named 'models'” | Fixing local imports during modular execution. |

### **Challenges Faced**

- **Residual Connections:** Initially misunderstood how skip connections bypass nonlinearities; later clarified that they aid gradient flow during backpropagation.  
- **Vanishing Gradient Mitigation:** Observed smoother training compared to plain CNNs due to identity mapping.  
- **Training Stability:** Adjusting the learning rate and batch normalization was crucial for stable convergence.  
- **Import Errors:** “`No module named 'models'`” was resolved by ensuring relative imports and setting working directory properly.  

### **Key Learnings**

- Residual blocks allow **deep networks to converge faster** without degradation.  
- Gradient visualization through **Grad-CAM** helps interpret what regions the CNN focuses on.  
- Early stopping after 3 epochs showed strong generalization with only ~0.8 train loss — confirming proper model regularization.  
- Visualization (`curves_cls.png` & `confusion_matrix.png`) revealed that most misclassifications occurred among semantically similar classes (e.g., cat vs dog, car vs truck).  

### **Insight**

ResNet’s architecture demonstrates that **depth alone isn’t sufficient** — the **flow of information through identity shortcuts** is what enables very deep networks to train effectively.  
This concept reshaped the understanding of neural scaling.

## 🔁 **Part 2 — Transformer: Sequence-to-Sequence Learning**

### **Task Overview**

- **Dataset:** Synthetic integer reversal (e.g., input: “1 2 3”, output: “3 2 1”)  
- **Architecture:** Transformer Encoder–Decoder  
- **Loss Function:** CrossEntropyLoss  
- **Optimizer:** Adam  
- **Epochs:** 20  
- **Performance:** BLEU Score = **100.00 %** 🎯

### **Sources Consulted**

| Type | Reference | Purpose |
|:--|:--|:--|
| 📄 Research Paper | *“Attention is All You Need” — Vaswani et al., NeurIPS 2017* | Core understanding of multi-head attention and positional encoding. |
| 📘 PyTorch Docs | [torch.nn.Transformer](https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html) | API for implementing encoder-decoder architecture. |
| 💻 Tutorial | PyTorch Seq2Seq Example | Setup for generating masks (`src_mask`, `tgt_mask`) and padding logic. |
| 💬 Stack Overflow | “AssertionError: attn_mask 4D instead of 2D” | Debugging shape mismatch in `multi_head_attention_forward`. |

### **Challenges Faced**

- **Mask Dimensions:** Encountered the common `AssertionError` regarding `attn_mask` being 4D; fixed by ensuring correct shape `(seq_len, seq_len)`.  
- **Training Collapse (NaN Loss):** Early versions produced NaN values due to uninitialized embeddings; resolved via proper Xavier initialization.  
- **Attention Visualization:** Extracting intermediate attention weights required manual hooks — improved interpretability later.  
- **BLEU Scoring:** Initially constant at 0; normalization and token alignment were fixed to yield BLEU = 100%.  

### **Key Learnings**

- Attention mechanisms allow the model to **learn dependencies without recurrence**, improving parallelism.  
- The Transformer stabilized quickly (by epoch 2), proving the power of attention over sequence length.  
- Visualization confirmed **diagonal alignment** in attention maps — representing correct reverse-position focus.  
- Hyperparameter sensitivity was high — small changes in learning rate or embedding size caused large performance variations.  

### **Insight**

The Transformer’s success underscores how **self-attention learns contextual relationships dynamically** without explicit positional recurrence.  
This architecture marked a paradigm shift in NLP — one that also extends into vision (ViTs) and speech models.

## 📚 **Cross-Model Insights**

| Concept | ResNet18 | Transformer | Shared Lesson |
|:--|:--|:--|:--|
| Gradient Flow | Managed via skip connections | Managed via layer normalization | Deep models require stabilizers |
| Interpretability | Grad-CAM | Attention Heatmaps | Visualization builds trust |
| Convergence | 3 epochs (stable) | 2 epochs (perfect BLEU) | Proper initialization critical |
| Core Mechanism | Residual Learning | Multi-Head Attention | Both propagate key features effectively |

## 🎓 **Overall Key Learnings**

1. **PyTorch API Mastery** — Understood data loaders, training loops, and state dict saving/loading.  
2. **Debugging Skills** — Learned to handle shape mismatches, missing imports, and NaN loss issues.  
3. **Visualization Importance** — Interpreting attention and activation maps enhanced understanding of model decision-making.  
4. **Performance vs Interpretability Trade-off** — While Transformers reach perfect accuracy, CNNs offer spatial explainability.  
5. **Reproducibility** — Managing random seeds and structured logging (`runs/cls`, `runs/mt`) ensured consistent results.  

## 🧩 **Conclusion**

This week served as a **practical bridge between foundational deep learning and modern architectures**.  
Implementing both **ResNet18** and **Transformer** from scratch deepened understanding of how residual pathways and self-attention mechanisms solve core optimization challenges in deep networks.  

Through iterative debugging, visualization, and metric analysis, I achieved:  
- **ResNet18 — 74.46% accuracy (CIFAR-10)**  
- **Transformer — 100% BLEU score (sequence reversal)**  

Beyond performance, the main takeaway was learning *how models think* — and how small architectural ideas like residual shortcuts or scaled dot-product attention revolutionize model learning efficiency.  

These experiments collectively represent significant growth in both **theory and practical PyTorch implementation skills**.
