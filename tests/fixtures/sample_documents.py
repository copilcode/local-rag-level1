"""Sample documents and data for testing"""

SAMPLE_PDF_TEXT = """
Artificial Intelligence and Machine Learning

Chapter 1: Introduction to AI

Artificial intelligence (AI) is a field of computer science that aims to create machines 
capable of performing tasks that typically require human intelligence. These tasks include 
learning, reasoning, problem-solving, perception, and language understanding.

Machine learning is a subset of AI that focuses on the development of algorithms and 
statistical models that enable computers to improve their performance on a specific task 
through experience, without being explicitly programmed.

Chapter 2: Natural Language Processing

Natural Language Processing (NLP) is a subfield of AI that focuses on the interaction 
between computers and humans using natural language. The goal is to enable computers 
to understand, interpret, and generate human language in a valuable way.

Applications of NLP include machine translation, sentiment analysis, chatbots, and 
information extraction. These technologies are becoming increasingly important in 
our digital age.

Chapter 3: Future Perspectives

The future of AI holds great promise with advances in deep learning, neural networks, 
and quantum computing. These technologies will likely transform industries such as 
healthcare, finance, and transportation.
"""

SAMPLE_JSON_DOCUMENT = {
    "title": "Machine Learning Best Practices",
    "author": "Dr. Jane Smith",
    "publication_date": "2024-01-15",
    "abstract": "This document outlines best practices for implementing machine learning projects in enterprise environments.",
    "sections": [
        {
            "title": "Data Preparation",
            "content": "Data preparation is crucial for successful machine learning projects. This includes data cleaning, normalization, and feature engineering. Quality data leads to better model performance.",
            "subsections": [
                {
                    "title": "Data Cleaning",
                    "content": "Remove outliers, handle missing values, and correct inconsistencies in the dataset."
                },
                {
                    "title": "Feature Engineering", 
                    "content": "Create new features from existing data to improve model performance and interpretability."
                }
            ]
        },
        {
            "title": "Model Selection",
            "content": "Choosing the right algorithm depends on the problem type, data size, and interpretability requirements. Consider linear models for interpretability and ensemble methods for performance.",
            "algorithms": [
                "Linear Regression",
                "Random Forest", 
                "Support Vector Machines",
                "Neural Networks"
            ]
        },
        {
            "title": "Evaluation Metrics",
            "content": "Use appropriate metrics for your problem type. Classification problems use accuracy, precision, recall, and F1-score. Regression problems use MSE, RMSE, and R-squared.",
            "metrics": {
                "classification": ["accuracy", "precision", "recall", "f1-score"],
                "regression": ["mse", "rmse", "r-squared", "mae"]
            }
        }
    ],
    "references": [
        "Hastie, T., Tibshirani, R., & Friedman, J. (2009). The elements of statistical learning.",
        "Bishop, C. M. (2006). Pattern recognition and machine learning.",
        "Murphy, K. P. (2012). Machine learning: a probabilistic perspective."
    ],
    "tags": ["machine-learning", "data-science", "best-practices", "enterprise"]
}

SAMPLE_EMAIL_THREAD = """From: alice@company.com
To: team@company.com
Subject: Project Alpha Update
Date: Mon, 15 Jan 2024 09:30:00 +0000

Hi Team,

I wanted to provide an update on Project Alpha. We've made significant progress this week:

1. Completed the data preprocessing pipeline
2. Implemented the initial ML model with 85% accuracy
3. Set up the CI/CD pipeline for automated testing

Next steps:
- Fine-tune the model hyperparameters
- Conduct user acceptance testing
- Prepare deployment documentation

Please let me know if you have any questions or concerns.

Best regards,
Alice

---

From: bob@company.com
To: alice@company.com, team@company.com  
Subject: RE: Project Alpha Update
Date: Mon, 15 Jan 2024 14:20:00 +0000

Alice,

Great progress! A few questions:

1. What's our target accuracy for the final model?
2. When do we expect to start the UAT phase?
3. Do we have the infrastructure ready for deployment?

Also, I noticed some performance issues during my testing. The model seems slow on large datasets. We might need to optimize the inference pipeline.

Thanks,
Bob

> On Mon, 15 Jan 2024 at 09:30, alice@company.com wrote:
> Hi Team,
> I wanted to provide an update on Project Alpha...

---

From: charlie@company.com
To: team@company.com
Subject: RE: Project Alpha Update - Infrastructure Ready
Date: Tue, 16 Jan 2024 08:45:00 +0000

Team,

Regarding Bob's question about infrastructure - yes, we have everything ready:

✓ Production Kubernetes cluster configured
✓ Monitoring and alerting set up
✓ Database migrations tested
✓ Load balancer configured

We can deploy as soon as the model is ready. I've also set up a staging environment that mirrors production for final testing.

The deployment process is fully automated through our GitOps pipeline.

Charlie
DevOps Team Lead

---

From: diana@company.com
To: team@company.com
Subject: RE: Project Alpha Update - UAT Timeline
Date: Tue, 16 Jan 2024 11:15:00 +0000

Hi everyone,

From the product side, here's our UAT timeline:

Week 1 (Jan 22-26): Internal testing with product team
Week 2 (Jan 29-Feb 2): Beta testing with select customers  
Week 3 (Feb 5-9): Full user acceptance testing
Week 4 (Feb 12-16): Bug fixes and final preparations

Target go-live date: February 19, 2024

This gives us enough buffer time before the Q1 deadline. Let me know if this timeline works for everyone.

Diana
Product Manager
"""

SAMPLE_HTML_DOCUMENT = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Deep Learning Fundamentals</title>
    <style>
        body { font-family: Arial, sans-serif; }
        .header { background-color: #f0f0f0; padding: 20px; }
        .content { margin: 20px; }
        .sidebar { display: none; }
    </style>
</head>
<body>
    <div class="header">
        <h1>Deep Learning Fundamentals</h1>
        <nav>
            <a href="#intro">Introduction</a>
            <a href="#networks">Neural Networks</a>
            <a href="#training">Training</a>
        </nav>
    </div>
    
    <div class="content">
        <section id="intro">
            <h2>Introduction to Deep Learning</h2>
            <p>Deep learning is a subset of machine learning that uses artificial neural networks 
            with multiple layers to model and understand complex patterns in data. It has 
            revolutionized fields such as computer vision, natural language processing, and 
            speech recognition.</p>
            
            <p>The term "deep" refers to the number of layers in the network. While traditional 
            neural networks have 2-3 layers, deep networks can have dozens or even hundreds 
            of layers.</p>
        </section>
        
        <section id="networks">
            <h2>Types of Neural Networks</h2>
            <ul>
                <li><strong>Feedforward Networks:</strong> Information moves in one direction 
                from input to output.</li>
                <li><strong>Convolutional Neural Networks (CNNs):</strong> Excellent for image 
                processing and computer vision tasks.</li>
                <li><strong>Recurrent Neural Networks (RNNs):</strong> Can process sequences 
                of data, useful for time series and natural language.</li>
                <li><strong>Long Short-Term Memory (LSTM):</strong> A type of RNN that can 
                learn long-term dependencies.</li>
                <li><strong>Transformer Networks:</strong> State-of-the-art for natural language 
                processing tasks.</li>
            </ul>
        </section>
        
        <section id="training">
            <h2>Training Deep Networks</h2>
            <p>Training deep neural networks involves several key concepts:</p>
            
            <h3>Backpropagation</h3>
            <p>The algorithm used to train neural networks by calculating gradients and 
            updating weights to minimize the loss function.</p>
            
            <h3>Optimization Algorithms</h3>
            <p>Common optimizers include:</p>
            <ul>
                <li>Stochastic Gradient Descent (SGD)</li>
                <li>Adam</li>
                <li>RMSprop</li>
                <li>AdaGrad</li>
            </ul>
            
            <h3>Regularization Techniques</h3>
            <p>Methods to prevent overfitting:</p>
            <ul>
                <li>Dropout</li>
                <li>Batch Normalization</li>
                <li>L1/L2 Regularization</li>
                <li>Early Stopping</li>
            </ul>
        </section>
        
        <div class="sidebar">
            <!-- This content should be filtered out in tests -->
            <h3>Advertisement</h3>
            <p>Buy our premium course!</p>
        </div>
    </div>
    
    <script>
        // This script content should be removed during HTML processing
        console.log('Page loaded');
        analytics.track('page_view');
    </script>
    
    <footer>
        <p>© 2024 Deep Learning Institute. All rights reserved.</p>
    </footer>
</body>
</html>"""

SAMPLE_RESEARCH_PAPER = """
Title: Advances in Transformer Architecture for Natural Language Understanding

Abstract:
This paper presents recent advances in transformer architecture specifically designed 
for natural language understanding tasks. We introduce novel attention mechanisms 
and positional encoding methods that improve performance on various NLP benchmarks.

1. Introduction

The transformer architecture, introduced by Vaswani et al. in 2017, has become the 
foundation for most state-of-the-art natural language processing models. The key 
innovation of transformers is the self-attention mechanism, which allows the model 
to weigh the importance of different parts of the input sequence when processing 
each element.

Recent work has focused on improving various components of the transformer:
- Multi-head attention mechanisms
- Positional encoding strategies  
- Layer normalization techniques
- Activation functions

2. Methodology

2.1 Enhanced Attention Mechanism

We propose a novel attention mechanism called "Contextual Multi-Head Attention" (CMHA) 
that incorporates context-aware weights. Unlike standard multi-head attention, CMHA 
dynamically adjusts attention heads based on the semantic context of the input.

The mathematical formulation for CMHA is:
CMHA(Q, K, V) = Concat(head_1, ..., head_h)W^O

where each head_i is computed as:
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V, C_i)

2.2 Positional Encoding

Traditional transformers use sinusoidal positional encoding. We introduce "Learnable 
Relative Positional Encoding" (LRPE) that adapts to the specific characteristics of 
the dataset during training.

3. Experimental Results

We evaluated our approach on several standard benchmarks:

3.1 GLUE Benchmark
- BERT-base: 78.3% average score
- Our model: 82.1% average score (+3.8% improvement)

3.2 SuperGLUE Benchmark  
- BERT-large: 71.5% average score
- Our model: 74.2% average score (+2.7% improvement)

3.3 Question Answering (SQuAD 2.0)
- BERT-base: 76.3% F1 score
- Our model: 79.1% F1 score (+2.8% improvement)

4. Analysis and Discussion

The improvements can be attributed to several factors:

4.1 Better Context Understanding
The CMHA mechanism allows the model to better capture long-range dependencies 
and contextual relationships between words.

4.2 Improved Position Awareness
LRPE helps the model better understand the relative positions of words, especially 
important for tasks involving syntactic parsing.

4.3 Computational Efficiency
Despite the improvements, our model maintains similar computational complexity to 
standard transformers, making it practical for real-world applications.

5. Conclusion

We have presented enhancements to the transformer architecture that lead to significant 
improvements on various NLP tasks. The proposed CMHA and LRPE techniques are general 
and can be applied to other transformer-based models.

Future work includes:
- Extending the approach to multimodal transformers
- Investigating the effectiveness on low-resource languages
- Developing more efficient attention mechanisms

References:
[1] Vaswani, A., et al. "Attention is all you need." NIPS 2017.
[2] Devlin, J., et al. "BERT: Pre-training of deep bidirectional transformers." NAACL 2019.
[3] Brown, T., et al. "Language models are few-shot learners." NeurIPS 2020.
"""

CONVERSATION_EXAMPLES = [
    {
        "role": "user",
        "content": "What is machine learning?"
    },
    {
        "role": "assistant", 
        "content": "Machine learning is a subset of artificial intelligence that enables computers to learn and make decisions from data without being explicitly programmed for each task."
    },
    {
        "role": "user",
        "content": "Can you explain different types of ML algorithms?"
    },
    {
        "role": "assistant",
        "content": "There are three main types: supervised learning (learns from labeled data), unsupervised learning (finds patterns in unlabeled data), and reinforcement learning (learns through interaction and rewards)."
    },
    {
        "role": "user", 
        "content": "What are some popular supervised learning algorithms?"
    },
    {
        "role": "assistant",
        "content": "Popular supervised learning algorithms include linear regression, logistic regression, decision trees, random forests, support vector machines, and neural networks."
    }
]

TEST_EMBEDDINGS = [
    [0.1, 0.2, 0.3, 0.4, 0.5],
    [0.2, 0.3, 0.4, 0.5, 0.6], 
    [0.3, 0.4, 0.5, 0.6, 0.7],
    [0.4, 0.5, 0.6, 0.7, 0.8],
    [0.5, 0.6, 0.7, 0.8, 0.9]
]

TEST_CHUNKS = [
    "Artificial intelligence is a field of computer science that aims to create intelligent machines.",
    "Machine learning is a subset of AI that enables computers to learn from data.",
    "Natural language processing focuses on the interaction between computers and human language.",
    "Deep learning uses neural networks with multiple layers to model complex patterns.",
    "Computer vision enables machines to interpret and understand visual information."
]