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
}
