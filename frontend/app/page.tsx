"use client";

import { useState, useMemo } from "react";
import SearchBar from "@/components/SearchBar";
import PaperCard from "@/components/PaperCard";
import EmptyState from "@/components/EmptyState";
import SkeletonLoader from "@/components/SkeletonLoader";
import InsightsPanel, { type InsightsData } from "@/components/InsightsPanel";
import ReaderModal from "@/components/ReaderModal";
import { searchPapers } from "@/lib/api";
import { Paper } from "@/types/paper";

// ── HMDR Lambda Slider ────────────────────────────────────────────────────────
function RankingWeightSlider({
  value,
  onChange,
}: {
  value: number;
  onChange: (v: number) => void;
}) {
  const label =
    value >= 0.8
      ? "Prioritising Relevance"
      : value <= 0.3
      ? "Prioritising Diversity"
      : "Balanced";

  return (
    <div className="space-y-2">
      <div className="flex justify-between items-center">
        <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
          HMDR Ranking Weight
        </span>
        <span className="text-xs text-indigo-600 font-bold">{label}</span>
      </div>
      <div className="flex items-center gap-2">
        <span className="text-xs text-emerald-600 font-medium whitespace-nowrap">🌍 Diversity</span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          className="flex-1 h-2 rounded-full appearance-none bg-gradient-to-r from-emerald-400 to-indigo-500 cursor-pointer accent-indigo-600"
          title={`λ = ${value.toFixed(2)} — controls Relevance ↔ Diversity in MMR formula`}
        />
        <span className="text-xs text-indigo-600 font-medium whitespace-nowrap">🎯 Relevance</span>
      </div>
      <p className="text-xs text-gray-400">
        λ = {value.toFixed(2)} — adjusts the Hybrid Diversity-Aware Ranker (HMDR) formula:{" "}
        <span className="font-mono">Score = λ·Sim − (1−λ)·Div</span>
      </p>
    </div>
  );
}

export default function Home() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [loading, setLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastQuery, setLastQuery] = useState("");

  // HMDR lambda (Relevance ↔ Diversity weight)
  const [lambdaParam, setLambdaParam] = useState(0.65);

  // Filters
  const [selectedTopic, setSelectedTopic] = useState<string | null>(null);
  const [selectedLanguage, setSelectedLanguage] = useState<string | null>(null);

  // Reader state
  const [selectedPaper, setSelectedPaper] = useState<Paper | null>(null);
  const [isReaderOpen, setIsReaderOpen] = useState(false);
  const [targetLanguage, setTargetLanguage] = useState("English");

  const handleSearch = async (query: string, language: string) => {
    setLoading(true);
    setError(null);
    setHasSearched(true);
    setLastQuery(query);
    setTargetLanguage(language);
    setSelectedTopic(null);
    setSelectedLanguage(null);

    try {
      const searchResults = await searchPapers(query, language, 0, 50, lambdaParam);
      setPapers(searchResults);
    } catch (err) {
      console.error(err);
      setError("Unable to fetch results right now. Please try again.");
      setPapers([]);
    } finally {
      setLoading(false);
    }
  };

  const handleRead = (paper: Paper) => {
    setSelectedPaper(paper);
    setIsReaderOpen(true);
  };

  const handleSuggestQuery = (query: string) => {
    handleSearch(query, targetLanguage || "English");
  };

  // Derived state for Grouped By Topic view
  const groupedPapers = useMemo(() => {
    let filtered = papers;
    if (selectedLanguage) {
      filtered = filtered.filter((p) => p.original_language === selectedLanguage);
    }
    if (selectedTopic) {
      filtered = filtered.filter((p) => p.cluster_label === selectedTopic);
    }

    const groups: Record<string, Paper[]> = {};
    filtered.forEach((p) => {
      const label = p.cluster_label || "General";
      if (!groups[label]) groups[label] = [];
      groups[label].push(p);
    });
    return groups;
  }, [papers, selectedLanguage, selectedTopic]);

  const languageStats = useMemo(() => {
    const counts: Record<string, number> = {};
    papers.forEach((p) => {
      const lang = p.original_language || "unknown";
      counts[lang] = (counts[lang] || 0) + 1;
    });
    return Object.entries(counts)
      .map(([name, value]) => ({ name, value }))
      .sort((a, b) => b.value - a.value);
  }, [papers]);

  const uniqueLanguages = useMemo(
    () => Array.from(new Set(papers.map((p) => p.original_language).filter(Boolean))),
    [papers]
  );
  const uniqueTopics = useMemo(
    () => Array.from(new Set(papers.map((p) => p.cluster_label).filter(Boolean))),
    [papers]
  );

  // The insights panel is derived from the results already on screen. It used to
  // fire a second full search (/api/data/insights) on every query, which doubled
  // the load on the backend for data the page already had.
  const insights = useMemo<InsightsData | null>(() => {
    if (papers.length === 0) return null;
    const total = papers.length;
    const topLanguages = languageStats.slice(0, 3).map((l) => l.name);
    const underrepresented = languageStats
      .filter((l) => l.value / total < 0.05)
      .map((l) => l.name);
    const topics = (uniqueTopics as string[]).slice(0, 3);
    const parts = [`${total} papers`];
    if (topLanguages.length) parts.push(`mostly in ${topLanguages.slice(0, 2).join(", ")}`);
    if (topics.length) parts.push(`led by ${topics.slice(0, 2).join(", ")}`);
    return {
      top_languages: topLanguages,
      underrepresented_languages: underrepresented,
      dominant_topics: topics,
      insight_summary: `Results for "${lastQuery}": ${parts.join(", ")}.`,
    };
  }, [papers, languageStats, uniqueTopics, lastQuery]);

  return (
    <main className="min-h-screen bg-gray-50 pb-20">
      <div className="max-w-7xl mx-auto px-4 py-12 md:py-16">
        {/* Header */}
        <div className="text-center mb-10">
          <h1 className="text-4xl md:text-5xl font-extrabold text-gray-900 mb-3 tracking-tight">
            Research-X
          </h1>
          <p className="text-lg text-gray-500 max-w-2xl mx-auto">
            An explainable, hybrid-ranking multilingual research discovery system.
          </p>
          <p className="text-xs text-indigo-500 mt-1 font-medium">
            Powered by HMDR · KMeans Clustering · Explainable AI
          </p>
        </div>

        {/* Search + HMDR Slider */}
        <div className="bg-white rounded-xl shadow-lg shadow-gray-200/50 p-6 md:p-8 mb-10 border border-gray-100 max-w-4xl mx-auto space-y-5">
          <SearchBar onSearch={handleSearch} isLoading={loading} />
          <div className="border-t border-gray-100 pt-5">
            <RankingWeightSlider value={lambdaParam} onChange={setLambdaParam} />
          </div>
        </div>

        {/* Main Layout Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-8">

          {/* Left Sidebar (Filters) */}
          <div className="lg:col-span-1">
            {hasSearched && !loading && papers.length > 0 && (
              <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-6 sticky top-6 space-y-6">
                <h3 className="font-bold text-gray-900">Filters</h3>

                <div>
                  <h4 className="text-sm font-semibold text-gray-500 uppercase tracking-wide mb-3">
                    Topic Cluster
                  </h4>
                  <div className="space-y-2">
                    <button
                      onClick={() => setSelectedTopic(null)}
                      className={`block w-full text-left px-2 py-1.5 rounded text-sm ${
                        !selectedTopic
                          ? "bg-blue-50 text-blue-700 font-medium"
                          : "text-gray-600 hover:bg-gray-50"
                      }`}
                    >
                      All Topics
                    </button>
                    {uniqueTopics.map((topic, idx) => (
                      <button
                        key={idx}
                        onClick={() => setSelectedTopic(topic as string)}
                        className={`block w-full text-left px-2 py-1.5 rounded text-sm ${
                          selectedTopic === topic
                            ? "bg-blue-50 text-blue-700 font-medium"
                            : "text-gray-600 hover:bg-gray-50"
                        }`}
                      >
                        {topic}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <h4 className="text-sm font-semibold text-gray-500 uppercase tracking-wide mb-3">
                    Language
                  </h4>
                  <div className="space-y-2">
                    <button
                      onClick={() => setSelectedLanguage(null)}
                      className={`block w-full text-left px-2 py-1.5 rounded text-sm ${
                        !selectedLanguage
                          ? "bg-blue-50 text-blue-700 font-medium"
                          : "text-gray-600 hover:bg-gray-50"
                      }`}
                    >
                      All Languages
                    </button>
                    {uniqueLanguages.map((lang, idx) => (
                      <button
                        key={idx}
                        onClick={() => setSelectedLanguage(lang as string)}
                        className={`block w-full text-left px-2 py-1.5 rounded text-sm capitalize ${
                          selectedLanguage === lang
                            ? "bg-blue-50 text-blue-700 font-medium"
                            : "text-gray-600 hover:bg-gray-50"
                        }`}
                      >
                        {lang}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Center Column (Results) */}
          <div className="lg:col-span-2 space-y-8">
            {loading ? (
              <SkeletonLoader />
            ) : error ? (
              <div className="text-center text-red-600 py-8 bg-white rounded-lg shadow-sm border border-red-50">
                <p className="font-medium">{error}</p>
              </div>
            ) : hasSearched && papers.length === 0 ? (
              <EmptyState
                message="No papers found"
                subMessage="Try adjusting your search query, or try one of these cross-lingual demos:"
                query={lastQuery}
                onSuggest={handleSuggestQuery}
              />
            ) : hasSearched && papers.length > 0 ? (
              <div className="space-y-10">
                {Object.entries(groupedPapers).map(([topic, groupPapers], idx) => (
                  <div key={idx} className="space-y-4">
                    <div className="flex items-center gap-3 pb-2 border-b border-gray-200">
                      <div className="w-8 h-8 rounded-full bg-blue-100 flex items-center justify-center text-blue-600 font-bold">
                        {idx + 1}
                      </div>
                      <h2 className="text-2xl font-bold text-gray-900">{topic}</h2>
                      <span className="ml-auto text-sm font-medium text-gray-500 bg-gray-100 px-3 py-1 rounded-full">
                        {groupPapers.length} papers
                      </span>
                    </div>
                    <div className="space-y-4">
                      {groupPapers.map((paper) => (
                        <PaperCard key={paper.id} paper={paper} onRead={handleRead} />
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-center py-12 text-gray-400">
                <p>Enter a topic above to start discovering global research.</p>
                <p className="text-xs mt-2 text-indigo-400">
                  Tip: adjust the HMDR slider to control the Relevance ↔ Diversity balance before searching.
                </p>
              </div>
            )}
          </div>

          {/* Right Sidebar (Insights Panel) */}
          <div className="lg:col-span-1 hidden lg:block">
            {hasSearched && !loading && insights && papers.length > 0 && (
              <InsightsPanel data={insights} languageStats={languageStats} />
            )}
          </div>
        </div>
      </div>

      <ReaderModal
        isOpen={isReaderOpen}
        onClose={() => setIsReaderOpen(false)}
        url={selectedPaper?.url || ""}
        title={selectedPaper?.title || ""}
        targetLanguage={targetLanguage}
      />
    </main>
  );
}
