"use client";

import { useEffect, useState } from "react";
import { fetchTranslatedArticle } from "@/lib/api";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface ReaderModalProps {
    isOpen: boolean;
    onClose: () => void;
    url: string;
    title: string;
    targetLanguage?: string;
}

export default function ReaderModal({
    isOpen,
    onClose,
    url,
    title,
    targetLanguage = "English",
}: ReaderModalProps) {
    const [loading, setLoading] = useState(false);
    const [content, setContent] = useState<string | null>(null);
    const [originalPreview, setOriginalPreview] = useState<string | null>(null);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        if (isOpen && url) {
            loadContent();
        } else {
            // Reset state when closed
            setContent(null);
            setOriginalPreview(null);
            setError(null);
        }
    }, [isOpen, url]);

    const loadContent = async () => {
        setLoading(true);
        setError(null);
        try {
            const data = await fetchTranslatedArticle(url, targetLanguage);
            setContent(data.translated_content);
            setOriginalPreview(data.original_content_preview);
        } catch (err) {
            console.error(err);
            setError("Failed to load article content. content extraction might be blocked by the source site.");
        } finally {
            setLoading(false);
        }
    };

    if (!isOpen) return null;

    return (
        <div className="fixed inset-0 z-50 flex justify-end">
            {/* Backdrop */}
            <div
                className="absolute inset-0 bg-black/20 backdrop-blur-sm transition-opacity"
                onClick={onClose}
            />

            {/* Slide-over panel */}
            <div className="relative w-full max-w-2xl bg-white shadow-2xl h-full flex flex-col overflow-hidden animate-slide-in-right">

                {/* Header */}
                <div className="px-6 py-4 border-b border-gray-100 flex justify-between items-center bg-white sticky top-0 z-10">
                    <div>
                        <h2 className="text-sm font-semibold text-gray-400 uppercase tracking-wider mb-1">
                            Reader View
                        </h2>
                        <h3 className="text-lg font-bold text-gray-900 leading-tight line-clamp-1" title={title}>
                            {title}
                        </h3>
                    </div>
                    <button
                        onClick={onClose}
                        className="p-2 hover:bg-gray-100 rounded-full transition-colors text-gray-500"
                    >
                        <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                    </button>
                </div>

                {/* Content */}
                <div className="flex-1 overflow-y-auto p-8 space-y-6">
                    {loading ? (
                        <div className="flex flex-col items-center justify-center h-64 space-y-4">
                            <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
                            <p className="text-gray-500 text-sm">Translating and formatting article...</p>
                        </div>
                    ) : error ? (
                        <div className="p-4 bg-red-50 text-red-600 rounded-lg text-sm">
                            {error}
                            <button
                                onClick={loadContent}
                                className="block mt-2 font-medium underline hover:text-red-700"
                            >
                                Try Again
                            </button>
                        </div>
                    ) : content ? (
                        <div className="prose prose-blue max-w-none">
                            <div className="font-serif text-lg leading-loose text-gray-800">
                                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                    {content}
                                </ReactMarkdown>
                            </div>

                            {originalPreview && (
                                <div className="mt-12 pt-8 border-t border-gray-100">
                                    <h4 className="text-sm font-bold text-gray-400 uppercase mb-4">Original Content Preview</h4>
                                    <div className="text-xs text-gray-500 font-mono bg-gray-50 p-4 rounded overflow-auto max-h-40">
                                        {originalPreview}
                                    </div>
                                </div>
                            )}
                        </div>
                    ) : null}
                </div>

                {/* Footer */}
                <div className="p-4 border-t border-gray-100 bg-gray-50 flex justify-between items-center text-sm text-gray-500">
                    <span>Translated to {targetLanguage} by AI</span>
                    <a
                        href={url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-blue-600 hover:underline flex items-center gap-1"
                    >
                        Open Original
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                        </svg>
                    </a>
                </div>
            </div>

            <style jsx global>{`
                @keyframes slide-in-right {
                    from { transform: translateX(100%); }
                    to { transform: translateX(0); }
                }
                .animate-slide-in-right {
                    animation: slide-in-right 0.3s cubic-bezier(0.16, 1, 0.3, 1);
                }
            `}</style>
        </div>
    );
}
