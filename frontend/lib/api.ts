import { Paper } from "@/types/paper";

const API_BASE =
    process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export async function searchPapers(
    query: string,
    preferredLanguage: string,
    offset: number = 0,
    limit: number = 20
): Promise<Paper[]> {
    const res = await fetch(`${API_BASE}/api/search/`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            query,
            preferred_language: preferredLanguage,
            limit,
            offset,
        }),
    });

    if (!res.ok) {
        throw new Error("Failed to fetch papers");
    }

    const data = await res.json();
    return data.papers ?? [];
}

export async function fetchTranslatedArticle(
    url: string,
    targetLanguage: string
): Promise<{ original_content_preview: string; translated_content: string }> {
    const res = await fetch(`${API_BASE}/api/research/translate-url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            url,
            target_language: targetLanguage,
        }),
    });

    if (!res.ok) {
        throw new Error("Failed to translate article");
    }

    return await res.json();
}
