import React from 'react';

export default function SkeletonLoader() {
    return (
        <div className="space-y-6">
            <div className="flex justify-between items-center mb-4 px-1">
                <div className="h-4 bg-gray-200 rounded w-32 animate-pulse"></div>
            </div>
            
            {[1, 2, 3, 4, 5].map((i) => (
                <div key={i} className="bg-white p-6 rounded-lg shadow-sm border border-gray-100 flex flex-col gap-4">
                    {/* Title */}
                    <div className="h-6 bg-gray-200 rounded w-3/4 animate-pulse"></div>
                    
                    {/* Abstract Lines */}
                    <div className="space-y-2 mt-2">
                        <div className="h-3 bg-gray-100 rounded w-full animate-pulse"></div>
                        <div className="h-3 bg-gray-100 rounded w-11/12 animate-pulse"></div>
                        <div className="h-3 bg-gray-100 rounded w-4/5 animate-pulse"></div>
                    </div>
                    
                    {/* Tags & Actions */}
                    <div className="flex justify-between items-center mt-4 pt-4 border-t border-gray-50">
                        <div className="flex gap-2">
                            <div className="h-5 bg-gray-100 rounded w-16 animate-pulse"></div>
                            <div className="h-5 bg-gray-100 rounded w-20 animate-pulse"></div>
                        </div>
                        <div className="h-8 bg-blue-100 rounded w-28 animate-pulse"></div>
                    </div>
                </div>
            ))}
        </div>
    );
}
