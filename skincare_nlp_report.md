# Unsupervised NLP Analysis: Skincare Product Reviews Topic Modeling

## a) Dataset

The skincare review dataset comprises 4,150 rows and 10 columns of customer feedback data. Key columns include numerical features (`Review_Upvotes`, `Review_Downvotes` as integers), categorical metadata (`Product`, `Brand`, `Verified_Buyer` as strings), temporal information (`Review_Date`, `Scrape_Date` as strings), and textual content (`Review_Title`, `Review_Text` as strings). The primary text column for analysis was `Review_Text`, containing detailed customer reviews with an average length of 246 characters and ranging from brief single-word responses to comprehensive 1,998-character evaluations. After preprocessing to remove missing values, 4,088 documents remained for topic modeling analysis.

## b) Algorithms Used

Two complementary topic modeling approaches were implemented. Non-negative Matrix Factorization (NMF) decomposes the document-term matrix into non-negative factors representing topics and their word distributions (Lee & Seung, 2001). NMF excels at discovering focused, interpretable topics through hard assignments but lacks the probabilistic foundation for uncertainty quantification. The configuration used 5 topics with regularization parameters α_W=0.1 and α_H=0.1, applied to TF-IDF vectorized text.

Latent Dirichlet Allocation (LDA) employs a generative probabilistic model where documents are mixtures of topics and topics are distributions over words (Blei et al., 2003). LDA naturally handles mixed-topic documents and provides interpretable probability distributions. The implementation used 5 topics with Dirichlet priors α=0.1 and β=0.1, fitted on bag-of-words representations using batch learning with 100 iterations.

## c) Results

Both models successfully identified five distinct thematic clusters. NMF topics focused on: (1) General product experience ("feel", "smooth", "soft", "clean"), (2) Product effectiveness ("work", "minute", "type"), (3) Application method ("work type", "feeling"), (4) Mask treatments ("mask", "leaf feeling", "exfoliating"), and (5) Texture outcomes ("smooth", "finger rubbed"). 

LDA revealed more semantically distinct themes: (1) Moisturizing effects ("moisture", "hydrating", "fresh"), (2) Application experience ("finger rubbed", "left feeling", "recommend"), (3) Immediate results ("wonderful", "extremely", "first time"), (4) Daily skincare routine ("daily", "dermalogica", "gentle"), and (5) Product sampling ("complimentary", "received", "light scent").

Exemplar documents for LDA Topic 1 included reviews emphasizing hydration: "This mask leaves my skin feeling incredibly hydrated and fresh" and "Love the moisture boost it gives my dry skin." Topic 4 exemplars focused on routine integration: "Use this daily as part of my Dermalogica regimen" and "Gentle enough for everyday use, makes my skin so smooth."

Visualizations revealed LDA's superior topic balance (standard deviation 0.28) compared to NMF's concentration in a single dominant topic (standard deviation 0.00). LDA achieved higher coherence scores (0.403 ± 0.105) versus NMF (0.245 ± 0.030).

## d) Critical Discussion and Next Steps

Topic modeling proves appropriate for this unlabeled review dataset, enabling exploratory discovery of latent themes without requiring predefined categories. The unsupervised approach reveals customer priorities around hydration, application experience, and routine integration that might inform product development strategies.

However, several limitations emerged. Topics show semantic overlap, particularly around sensory experiences ("feel", "smooth"). Results demonstrate sensitivity to preprocessing choices—our stopword removal may have eliminated contextually important terms. Additionally, the risk of over-interpreting computationally derived topics without domain expert validation remains significant.

A practical next step involves using discovered topic distributions as features for supervised sentiment classification, potentially predicting review ratings or recommendation likelihood. Alternatively, refining preprocessing by incorporating domain-specific term handling and experimenting with different topic numbers could improve coherence scores and topic distinctiveness, ultimately enhancing the model's utility for business intelligence applications.