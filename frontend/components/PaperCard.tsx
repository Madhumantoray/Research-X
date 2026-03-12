"use client";

import { useState } from "react";
import { Paper } from "@/types/paper";

interface PaperCardProps {
    paper: Paper;
    onRead: (paper: Paper) => void;
}

export default function PaperCard({ paper, onRead }: PaperCardProps) {
    const [isExpanded, setIsExpanded] = useState(false);
    const abstract = paper.abstract || "";
    const shouldTruncate = abstract.length > 300;

    return (
        <div className="bg-white p-6 rounded-lg shadow-sm hover:shadow-md transition-shadow border border-gray-200 group">
            <h3 className="text-xl font-bold text-gray-900 mb-2">
                <button
                    onClick={() => onRead(paper)}
                    className="text-left hover:text-blue-600 hover:underline focus:outline-none"
                >
                    {paper.title}
                </button>
            </h3>

            {abstract && (
                <div className="text-gray-600 mb-4 leading-relaxed">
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
                    {paper.url && (
                        <a
                            href={paper.url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-gray-400 hover:text-gray-600 text-sm flex items-center"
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
                        Read Full Article
                    </button>
                </div>
            </div>
        </div>
    );
}
