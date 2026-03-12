"use client";

import { useState } from "react";
import SearchBar from "@/components/SearchBar";
import PaperCard from "@/components/PaperCard";
import EmptyState from "@/components/EmptyState";
import { searchPapers } from "@/lib/api";
import { Paper } from "@/types/paper";

import ReaderModal from "@/components/ReaderModal";

export default function Home() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Pagination state
  const [page, setPage] = useState(1);
  const [currentQuery, setCurrentQuery] = useState("");
  // We don't know total count from global search often, so we rely on whether we got full limit results
  const [hasNextPage, setHasNextPage] = useState(true);

  // Reader state
  const [selectedPaper, setSelectedPaper] = useState<Paper | null>(null);
  const [isReaderOpen, setIsReaderOpen] = useState(false);
  const [targetLanguage, setTargetLanguage] = useState("English"); // Could be dynamic based on user pref

  const handleSearch = async (query: string, language: string) => {
    setLoading(true);
    setError(null);
    setHasSearched(true);
    setTargetLanguage(language); // Capture the language for translation
    setCurrentQuery(query);
    setPage(1);

    try {
      const results = await searchPapers(query, language, 0, 10);
      setPapers(results);
      // If we got fewer than 10 results, we reached the end
      setHasNextPage(results.length === 10);
    } catch (err) {
      console.error(err);
      setError("Unable to fetch results right now. Please try again.");
      setPapers([]);
    } finally {
      setLoading(false);
    }
  };

  const handlePageChange = async (newPage: number) => {
    if (newPage < 1 || loadingMore) return;

    setLoadingMore(true);
    setLoadingMore(true);
    const offset = (newPage - 1) * 10;

    try {
      const results = await searchPapers(currentQuery, targetLanguage, offset, 10);
      setPapers(results); // Replace, don't append
      setPage(newPage);
      setHasNextPage(results.length === 10);

      // Scroll to top of results
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      console.error("Failed to change page", err);
    } finally {
      setLoadingMore(false);
    }
  };

  const handleRead = (paper: Paper) => {
    setSelectedPaper(paper);
    setIsReaderOpen(true);
  };

  return (
    <main className="min-h-screen bg-gray-50">
      <div className="max-w-5xl mx-auto px-4 py-12 md:py-16">
        {/* Header */}
        <div className="text-center mb-12">
          <div className="inline-block p-3 rounded-full bg-blue-100 mb-4">
            <svg className="w-8 h-8 text-blue-600" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253" />
            </svg>
          </div>
          <h1 className="text-4xl md:text-5xl font-extrabold text-gray-900 mb-3 tracking-tight">
            Research-X
          </h1>
          <p className="text-lg text-gray-600 max-w-2xl mx-auto">
            Discover global research in any language.
            <span className="block sm:inline sm:ml-1">Breaking down language barriers in science.</span>
          </p>
        </div>

        {/* Search Section */}
        <div className="bg-white rounded-xl shadow-lg shadow-gray-200/50 p-6 md:p-8 mb-10 border border-gray-100">
          <SearchBar onSearch={handleSearch} isLoading={loading} />
        </div>

        {/* Results Section */}
        <div className="space-y-6">
          {loading ? (
            <div className="flex flex-col items-center justify-center py-12">
              <div className="animate-spin rounded-full h-10 w-10 border-b-2 border-blue-600 mb-4"></div>
              <p className="text-gray-500 animate-pulse">Searching global repositories...</p>
            </div>
          ) : error ? (
            <div className="text-center text-red-600 py-8 bg-white rounded-lg shadow-sm border border-red-50">
              <p className="font-medium">{error}</p>
            </div>
          ) : hasSearched && papers.length === 0 ? (
            <EmptyState
              message="No papers found"
              subMessage="We couldn't find any papers matching your query. The external service might be rate-limited, or the topic is too specific."
            />
          ) : hasSearched && papers.length > 0 ? (
            <div className="space-y-1">
              <div className="flex justify-between items-center mb-4 px-1">
                <h2 className="text-sm font-semibold text-gray-500 uppercase tracking-wider">
                  Found {papers.length} Results
                </h2>
              </div>
              <div className="space-y-4">
                {papers.map((paper) => (
                  <PaperCard key={paper.id} paper={paper} onRead={handleRead} />
                ))}
              </div>

              {/* Pagination Controls */}
              {papers.length > 0 && (
                <div className="pt-8 border-t border-gray-100 flex flex-col items-center gap-4">
                  <div className="flex items-center justify-center gap-2 overflow-x-auto max-w-full pb-2">
                    <button
                      onClick={() => handlePageChange(page - 1)}
                      disabled={page === 1 || loadingMore}
                      className="px-3 py-1 text-sm text-gray-600 border border-gray-300 rounded hover:bg-gray-50 disabled:opacity-50"
                    >
                      &lt;
                    </button>

                    {/* Numbered Pagination Logic */}
                    {(() => {
                      const totalPages = 100; // Simulated limit
                      const visiblePages = 5;
                      let startPage = Math.max(1, page - Math.floor(visiblePages / 2));
                      let endPage = Math.min(totalPages, startPage + visiblePages - 1);

                      if (endPage - startPage + 1 < visiblePages) {
                        startPage = Math.max(1, endPage - visiblePages + 1);
                      }

                      const pages = [];
                      for (let i = startPage; i <= endPage; i++) {
                        pages.push(i);
                      }
                      return pages.map(p => (
                        <button
                          key={p}
                          onClick={() => handlePageChange(p)}
                          disabled={loadingMore}
                          className={`px-3 py-1 text-sm rounded border ${page === p
                            ? 'bg-blue-600 text-white border-blue-600'
                            : 'bg-white text-gray-700 border-gray-300 hover:bg-gray-50'
                            }`}
                        >
                          {p}
                        </button>
                      ));
                    })()}

                    <button
                      onClick={() => handlePageChange(page + 1)}
                      disabled={!hasNextPage || loadingMore}
                      className="px-3 py-1 text-sm text-gray-600 border border-gray-300 rounded hover:bg-gray-50 disabled:opacity-50"
                    >
                      &gt;
                    </button>
                  </div>
                  <div className="text-xs text-gray-400">
                    Page {page} of ~100
                  </div>
                </div>
              )}
            </div>
          ) : (
            // Initial state (before search)
            <div className="text-center py-12 text-gray-400">
              <p>Enter a topic above to start discovering research.</p>
            </div>
          )}
        </div>
      </div>

      {/* Reader Modal */}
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
