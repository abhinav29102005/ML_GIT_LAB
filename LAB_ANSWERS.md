# Part 1: Understanding Version Control in ML - Answers

### 1. Why is version control important in ML projects?
Version control is critical in ML because it allows teams to track changes in both code and experiments. It provides a historical record of what models were tried, what hyperparameters were used, and how data preprocessing evolved. This ensures reproducibility, which is fundamental in data science. It also facilitates collaboration by allowing multiple members (Data Preprocessing, Feature Engineering, Model Training) to work on different parts of the pipeline without overwriting each other's work.

### 2. What problems occur if Git is not used?
Without Git, team members might:
- Accidentally overwrite each other's code.
- Lose track of which version of the code produced a specific model result.
- Struggle to revert to a previous working state if a new experiment fails.
- Waste time manually sharing files and merging changes.
- Lack a clear history of the project's evolution.

### 3. Why should datasets and trained models be handled carefully in Git?
Datasets and trained models are often very large (binary files). Standard Git is not optimized for large files; storing them directly can make the repository slow and bloated. 
- **Datasets**: Should often be versioned using specialized tools like DVC (Data Version Control) or stored in cloud storage with only pointers or hash files in Git.
- **Trained Models**: Are also large binary blobs. Committing them frequently can lead to enormous repo sizes. They are better managed in a model registry or external storage.
Additionally, sensitive data in datasets must be kept out of public repositories for privacy and security reasons.
