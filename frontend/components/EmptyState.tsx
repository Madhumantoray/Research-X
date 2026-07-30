interface EmptyStateProps {
    message?: string;
    subMessage?: string;
    query?: string;
    onSuggest?: (query: string) => void;
}

// Hard query demos — these show cross-lingual coverage that English-only search misses
const HARD_QUERY_DEMOS = [
    {
        query: "impact of AI on rural healthcare India",
        hint: "Finds Hindi-language papers missed by English search",
    },
    {
        query: "deep learning Chinese medical NLP",
        hint: "Surfaces Chinese-language research not in English baseline",
    },
    {
        query: "renewable energy policy Africa multilingual",
        hint: "Arabic & French African sources via multilingual pipeline",
    },
    {
        query: "federated learning privacy mobile devices",
        hint: "Cross-lingual diversity + MMR re-ranking demo",
    },
];

function RelatedQueryPill({
    query,
    hint,
    onClick,
}: {
    query: string;
    hint: string;
    onClick: (q: string) => void;
}) {
    return (
        <button
            onClick={() => onClick(query)}
            className="text-left group w-full border border-indigo-100 bg-indigo-50 hover:bg-indigo-100 hover:border-indigo-300 rounded-lg px-4 py-3 transition-all duration-150"
        >
            <p className="text-sm font-semibold text-indigo-800 group-hover:text-indigo-900">
                🔍 &ldquo;{query}&rdquo;
            </p>
            <p className="text-xs text-indigo-500 mt-0.5">{hint}</p>
        </button>
    );
}

export default function EmptyState({
    message = "No results found",
    subMessage = "Results unavailable — possibly rate-limited or no matches. Try a suggested query below.",
    query,
    onSuggest,
}: EmptyStateProps) {
    // Pick 3 suggestions, preferring ones different from the current query
    const suggestions = HARD_QUERY_DEMOS.filter(
        (d) => !query || !d.query.toLowerCase().includes(query.toLowerCase().slice(0, 8))
    ).slice(0, 3);

    return (
        <div className="flex flex-col items-center justify-center py-12 px-6 text-center bg-white rounded-lg border border-gray-100 border-dashed space-y-6">
            {/* Icon */}
            <div className="bg-gray-50 p-4 rounded-full">
                <svg
                    className="w-10 h-10 text-gray-400"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                    xmlns="http://www.w3.org/2000/svg"
                >
                    <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={1.5}
                        d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
                    />
                </svg>
            </div>

            {/* Message */}
            <div>
                <h3 className="text-lg font-semibold text-gray-900 mb-1">{message}</h3>
                <p className="text-gray-500 max-w-sm text-sm">{subMessage}</p>
            </div>

            {/* Intelligent Query Suggestions */}
            {onSuggest && (
                <div className="w-full max-w-md space-y-3">
                    <p className="text-xs font-bold text-gray-400 uppercase tracking-wider">
                        🌍 Try a cross-lingual hard query
                    </p>
                    {suggestions.map((s) => (
                        <RelatedQueryPill
                            key={s.query}
                            query={s.query}
                            hint={s.hint}
                            onClick={onSuggest}
                        />
                    ))}
                    <p className="text-xs text-gray-400 pt-1">
                        These queries demonstrate multilingual retrieval — results English-only search would miss.
                    </p>
                </div>
            )}
        </div>
    );
}
