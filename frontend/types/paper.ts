export interface Paper {
  id: string;
  title: string;
  abstract?: string | null;
  authors?: string[];
  year?: number | null;
  url?: string | null;
  original_language?: string;
  source: string;

  // Translation fields
  original_title?: string;
  original_snippet?: string;
  is_translated?: boolean;
  translation_target?: string;

  // Clustering fields
  cluster_id?: number;
  cluster_label?: string;
  cluster_color?: string;

  // ML Transparency fields (populated when DEBUG_RANKING=True)
  confidence?: string;         // "⭐ High relevance" | "⚠️ Medium relevance" | "🔵 Low relevance"
  reason?: string;             // Explainable AI: "Matched because: high semantic similarity + unique source"
  semantic_score?: number;     // Cosine similarity [0, 1]
  diversity_score?: number;    // MMR diversity penalty [0, 1]
  final_score?: number;        // λ·semantic − (1−λ)·diversity
}
