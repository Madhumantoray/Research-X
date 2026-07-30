const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export interface SearchOptions {
  language?: string;
  offset?: number;
  limit?: number;
  /** HMDR lambda: 1.0 = pure relevance, 0.0 = pure diversity. Default 0.65 */
  lambda_param?: number;
}

export async function searchPapers(
  query: string,
  language: string,
  offset: number = 0,
  limit: number = 10,
  lambda_param: number = 0.65,
) {
  const response = await fetch(`${API_BASE_URL}/api/search/`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      query,
      preferred_language: language,
      offset,
      limit,
      lambda_param,
    }),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Search request failed (${response.status}): ${detail}`);
  }

  const data = await response.json();
  return data.papers || [];
}

export async function processResearch(query: string, targetLanguage: string) {
  const response = await fetch(`${API_BASE_URL}/api/research/process`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ query, target_language: targetLanguage }),
  });

  if (!response.ok) {
    throw new Error('Research processing failed');
  }

  return response.json();
}

export async function translateUrl(url: string, targetLanguage: string) {
  const response = await fetch(`${API_BASE_URL}/api/research/translate-url`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ url, target_language: targetLanguage }),
  });

  if (!response.ok) {
    throw new Error('Translation failed');
  }

  return response.json();
}

export async function fetchTranslatedArticle(url: string, targetLanguage: string = 'English') {
  return translateUrl(url, targetLanguage);
}

export async function fetchInsights(query: string) {
  const response = await fetch(`${API_BASE_URL}/api/data/insights`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ query }),
  });

  if (!response.ok) {
    throw new Error('Failed to fetch insights');
  }

  return response.json();
}
