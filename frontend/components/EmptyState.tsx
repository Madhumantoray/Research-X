interface EmptyStateProps {
    message?: string;
    subMessage?: string;
}

export default function EmptyState({
    message = "No results found",
    subMessage = "Results unavailable (possibly rate-limited or no matches found). Try again later."
}: EmptyStateProps) {
    return (
        <div className="flex flex-col items-center justify-center py-16 px-4 text-center bg-white rounded-lg border border-gray-100 border-dashed">
            <div className="bg-gray-50 p-4 rounded-full mb-4">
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
            <h3 className="text-lg font-semibold text-gray-900 mb-1">
                {message}
            </h3>
            <p className="text-gray-500 max-w-sm">
                {subMessage}
            </p>
        </div>
    );
}
