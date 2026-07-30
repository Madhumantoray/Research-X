"use client";

import { useState } from "react";
import { Paper } from "@/types/paper";

interface PaperCardProps {
    paper: Paper;
    onRead: (paper: Paper) => void;
}

function ConfidenceBadge({ confidence }: { confidence?: string }) {
    if (!confidence) return null;
    const isHigh = confidence.includes("High");
    const isMed = confidence.includes("Medium");
    return (
        <span
            className={`inline-flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded-full border ${
                isHigh
                    ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                    : isMed
                    ? "bg-amber-50 text-amber-700 border-amber-200"
                    : "bg-slate-50 text-slate-600 border-slate-200"
            }`}
            title={`ML Confidence: ${confidence}`}
        >
            {confidence}
        </span>
    );
}

function RankingScores({
    semantic_score,
    diversity_score,
    final_score,
}: {
    semantic_score?: number;
    diversity_score?: number;
    final_score?: number;
}) {
    const [open, setOpen] = useState(false);
    if (semantic_score === undefined) return null;

    return (
        <div className="mt-1">
            <button
                onClick={() => setOpen(!open)}
                className="text-xs text-gray-400 hover:text-indigo-500 flex items-center gap-1 transition-colors"
            >
                <svg
                    className={`w-3 h-3 transition-transform ${open ? "rotate-90" : ""}`}
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                >
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                </svg>
                ML Ranking Scores
            </button>
            {open && (
                <div className="mt-1.5 pl-3 border-l-2 border-indigo-100 space-y-0.5 text-xs font-mono text-gray-500">
                    <div>
                        semantic_score ={" "}
                        <span className="text-indigo-600 font-bold">{semantic_score?.toFixed(4)}</span>
                    </div>
                    <div>
                        diversity_score ={" "}
                        <span className="text-orange-500 font-bold">{diversity_score?.toFixed(4)}</span>
                    </div>
                    <div>
                        final_score ={" "}
                        <span className="text-emerald-600 font-bold">{final_score?.toFixed(4)}</span>
                    </div>
                </div>
            )}
        </div>
    );
}

export default function PaperCard({ paper, onRead }: PaperCardProps) {
    const [isExpanded, setIsExpanded] = useState(false);
    const abstract = paper.abstract || "";
    const shouldTruncate = abstract.length > 300;

    return (
        <div className="bg-white p-6 rounded-lg shadow-sm hover:shadow-lg hover:scale-[1.01] transition-all duration-200 border border-gray-200 group">
            {/* Title + Confidence Badge */}
            <div className="flex flex-wrap items-start gap-2 mb-2">
                <h3 className="text-xl font-bold text-gray-900 flex-1">
                    <button
                        onClick={() => onRead(paper)}
                        className="text-left hover:text-blue-600 hover:underline focus:outline-none"
                    >
                        {paper.title}
                    </button>
                </h3>
                <ConfidenceBadge confidence={paper.confidence} />
            </div>

            {/* Abstract */}
            {abstract && (
                <div className="text-gray-600 mb-3 leading-relaxed">
                    <p className={!isExpanded && shouldTruncate ? "line-clamp-3" : ""}>
                        {abstract}
                    </p>
                    {shouldTruncate && (
                        <button
                            onClick={() => setIsExpanded(!isExpanded)}
                            className="text-blue-600 text-sm font-medium mt-1 hover:underline focus:outline-none"
                        >
                            {isExpanded ? "Show less" : "... Show more"}
                        </button>
                    )}
                </div>
            )}

            {/* Explainable AI — "Why this result?" */}
            {paper.reason && (
                <div className="flex items-start gap-2 bg-indigo-50 border border-indigo-100 rounded-lg px-3 py-2 mb-3 text-xs text-indigo-700">
                    <svg className="w-3.5 h-3.5 mt-0.5 flex-shrink-0 text-indigo-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                    </svg>
                    <span>{paper.reason}</span>
                </div>
            )}

            {/* ML Ranking Scores (collapsible) */}
            <RankingScores
                semantic_score={paper.semantic_score}
                diversity_score={paper.diversity_score}
                final_score={paper.final_score}
            />

            {/* Original language toggle */}
            {paper.is_translated && paper.original_title && (
                <details className="mt-2 text-sm group/details">
                    <summary className="cursor-pointer text-gray-400 hover:text-gray-600 list-none flex items-center gap-1">
                        <svg className="w-3 h-3 group-open/details:rotate-90 transition-transform" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" /></svg>
                        Show Original Text ({paper.original_language})
                    </summary>
                    <div className="mt-2 pl-4 border-l-2 border-gray-100 italic text-gray-500">
                        <p className="font-semibold mb-1">{paper.original_title}</p>
                        <p>{paper.original_snippet || "No snippet available"}</p>
                    </div>
                </details>
            )}

            {/* Footer row */}
            <div className="flex flex-wrap items-center justify-between mt-4 border-t border-gray-100 pt-4 gap-4">
                <div className="flex flex-wrap gap-2 text-sm text-gray-500 items-center">
                    {paper.year && (
                        <span className="bg-gray-100 text-gray-700 px-2 py-0.5 rounded font-medium">
                            {paper.year}
                        </span>
                    )}
                    {paper.original_language && (
                        <span className="bg-blue-50 text-blue-700 px-2 py-0.5 rounded font-medium border border-blue-100">
                            Orig: {paper.original_language}
                        </span>
                    )}
                    {paper.is_translated && (
                        <span className="bg-green-50 text-green-700 px-2 py-0.5 rounded font-medium border border-green-100 flex items-center gap-1">
                            <span className="text-xs">Translated to {paper.translation_target}</span>
                        </span>
                    )}
                    <span className="flex items-center">
                        <span className="mr-1 text-gray-400">•</span>
                        Source: <span className="font-medium capitalize text-gray-700 ml-1">{paper.source}</span>
                    </span>
                </div>

                <div className="flex items-center gap-2">
                    <button
                        onClick={() => {
                            const bibtex = `@article{${paper.id},\n  title={${paper.title}},\n  url={${paper.url || ''}}\n}`;
                            navigator.clipboard.writeText(bibtex);
                            alert("BibTeX copied to clipboard!");
                        }}
                        className="text-gray-500 hover:text-gray-700 text-sm font-medium border border-gray-200 px-3 py-1.5 rounded-lg flex items-center gap-1 bg-white hover:bg-gray-50"
                        title="Export BibTeX"
                    >
                        BibTeX
                    </button>

                    <button
                        onClick={() => {
                            const saved = JSON.parse(localStorage.getItem("saved_papers") || "[]");
                            if (!saved.find((p: Paper) => p.id === paper.id)) {
                                saved.push(paper);
                                localStorage.setItem("saved_papers", JSON.stringify(saved));
                                alert("Paper saved to bookmarks!");
                            } else {
                                alert("Paper already saved.");
                            }
                        }}
                        className="text-gray-500 hover:text-blue-600 text-sm font-medium border border-gray-200 px-3 py-1.5 rounded-lg flex items-center gap-1 bg-white hover:bg-blue-50"
                        title="Bookmark Paper"
                    >
                        Save
                    </button>

                    {paper.url && (
                        <a
                            href={paper.url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-gray-400 hover:text-gray-600 p-2 flex items-center bg-gray-50 rounded-lg"
                            title="Open external link"
                        >
                            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                            </svg>
                        </a>
                    )}
                    <button
                        onClick={() => onRead(paper)}
                        className="bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-lg text-sm font-medium transition-colors shadow-sm flex items-center gap-2"
                    >
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253" />
                        </svg>
                        Read
                    </button>
                </div>
            </div>
        </div>
    );
}
