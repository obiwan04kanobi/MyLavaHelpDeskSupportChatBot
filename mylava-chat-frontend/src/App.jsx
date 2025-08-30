import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';

const generateSessionId = () => crypto.randomUUID();

const FILTERED_PHRASES = [
  'hi', 'hello', 'hey', 'how are you', 'whats up', 'good morning', 'good afternoon', 'good evening',
  'thanks', 'thank you', 'thx', 'ok', 'okay', 'cool', 'got it', 'sounds good'
];

// Simple loading spinner component
const LoadingSpinner = () => (
  <div className="flex items-center space-x-1">
    <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce"></div>
    <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style={{animationDelay: '0.1s'}}></div>
    <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style={{animationDelay: '0.2s'}}></div>
  </div>
);

const App = () => {
    const [sessionId, setSessionId] = useState('');
    const [messages, setMessages] = useState([
        {
            id: crypto.randomUUID(),
            text: "Hello! I'm the Mylava support assistant. How can I help you with the app today?",
            isUser: false,
        },
    ]);
    const [input, setInput] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const messagesEndRef = useRef(null);

    const CHAT_API_URL = '/chat-stream'; // Updated to match your backend
    const FEEDBACK_API_URL = '/feedback';

    useEffect(() => {
        setSessionId(generateSessionId());
    }, []);

    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages]);

    const handleInputChange = (e) => {
        setInput(e.target.value);
    };

    const handleFeedback = async (messageId, isResolved) => {
        const messageIndex = messages.findIndex(msg => msg.id === messageId);
        if (messageIndex > 0) {
            const botMessage = messages[messageIndex];
            const userMessage = messages[messageIndex - 1];
            
            // Update the message to show feedback was given and set the feedback type
            setMessages(prevMessages =>
                prevMessages.map(msg =>
                    msg.id === messageId ? { 
                        ...msg, 
                        feedbackGiven: true, 
                        feedbackType: isResolved ? 'positive' : 'negative' 
                    } : msg
                )
            );
            
            if (isResolved) {
                try {
                    await fetch(FEEDBACK_API_URL, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json', 'accept': 'application/json' },
                        body: JSON.stringify({
                            query: userMessage.text,
                            resolution: botMessage.text,
                            is_resolved: true,
                        }),
                    });
                } catch (error) {
                    console.error("Failed to send feedback:", error);
                }
            }
        }
    };

    const handleSubmit = async (e) => {
        if (e) e.preventDefault();
        if (!input.trim() || isLoading || !sessionId) return;

        const userQuery = input;
        const userMessage = { id: crypto.randomUUID(), text: userQuery, isUser: true };
        const botMessageId = crypto.randomUUID();
        const isFilteredPhrase = FILTERED_PHRASES.includes(userQuery.toLowerCase().trim().replace(/[^\w\s]/gi, ''));

        const placeholderBotMessage = {
            id: botMessageId,
            text: '',
            isUser: false,
            requiresFeedback: !isFilteredPhrase,
            feedbackGiven: false,
        };

        setMessages(prev => [...prev, userMessage, placeholderBotMessage]);
        setInput('');
        setIsLoading(true);

        try {
            const response = await fetch(CHAT_API_URL, {
                method: 'POST',
                headers: { 
                    'Content-Type': 'application/json', 
                    'accept': 'application/x-ndjson' // Updated to match backend
                },
                body: JSON.stringify({ 
                    query: userQuery, 
                    session_id: sessionId 
                }),
            });

            if (!response.ok || !response.body) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop() || ''; // Keep the incomplete line in buffer

                for (const line of lines) {
                    if (line.trim() === '') continue;
                    
                    try {
                        const chunk = JSON.parse(line);
                        console.log('Received chunk:', chunk); // Debug log

                        setMessages(prev => prev.map(msg => {
                            if (msg.id === botMessageId) {
                                // Handle different chunk types based on your backend logic
                                if (chunk.is_final && chunk.answer) {
                                    // Final non-streamed answer (replaces text)
                                    return { ...msg, text: chunk.answer };
                                }
                                
                                if (chunk.is_final_translation) {
                                    // Final translated response (replaces text)
                                    return { ...msg, text: chunk.answer };
                                }
                                
                                if (chunk.is_interim) {
                                    // Interim message like "Processing Hindi query..." (replaces text)
                                    return { ...msg, text: chunk.answer };
                                }
                                
                                if (chunk.is_final) {
                                    // End of stream signal with no answer, keep current text
                                    return msg;
                                }
                                
                                // Regular streaming chunk (append to text)
                                if (chunk.answer) {
                                    return { ...msg, text: msg.text + chunk.answer };
                                }
                            }
                            return msg;
                        }));

                    } catch (error) {
                        console.error("Failed to parse stream chunk:", line, error);
                    }
                }
            }

        } catch (error) {
            console.error("Failed to fetch chat response:", error);
            setMessages(prev => prev.map(msg =>
                msg.id === botMessageId
                    ? { ...msg, text: "Sorry, I'm having trouble connecting. Please try again." }
                    : msg
            ));
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div className="min-h-screen bg-gray-200 flex items-center justify-center p-4 font-sans">
            <div className="flex flex-col w-full max-w-md h-[90vh] max-h-[800px] bg-white rounded-2xl shadow-2xl overflow-hidden">
                <header className="bg-blue-600 shadow-md p-4 flex-shrink-0">
                    <h1 className="text-xl font-bold text-white text-center">Mylava Support</h1>
                </header>
                
                <div className="flex-1 overflow-y-auto p-4 space-y-2 bg-gray-100">
                    {messages.map((msg) => (
                        <div key={msg.id}>
                            <div className={`flex ${msg.isUser ? 'justify-end' : 'justify-start'}`}>
                                <div
                                    className={`max-w-xs md:max-w-md p-3 rounded-lg shadow-md ${
                                        msg.isUser
                                            ? 'bg-blue-500 text-white'
                                            : 'bg-white text-gray-800'
                                    }`}
                                >
                                    {isLoading && !msg.isUser && msg.text === '' ? (
                                        <div className="flex items-center space-x-2">
                                            <LoadingSpinner />
                                            <span className="text-sm text-gray-500">Thinking...</span>
                                        </div>
                                    ) : (
                                        msg.isUser ? (
                                            <div className="whitespace-pre-wrap">{msg.text}</div>
                                        ) : (
                                            <div className="prose prose-sm max-w-none">
                                                <ReactMarkdown>
                                                    {msg.text}
                                                </ReactMarkdown>
                                            </div>
                                        )
                                    )}
                                </div>
                            </div>
                            
                            {/* Feedback section */}
                            {!msg.isUser && !isLoading && msg.requiresFeedback && msg.text && (
                                <div className="flex justify-start items-center mt-2 ml-2 space-x-2">
                                    {!msg.feedbackGiven ? (
                                        <>
                                            <p className="text-xs text-gray-500">Was this helpful?</p>
                                            <button 
                                                onClick={() => handleFeedback(msg.id, true)} 
                                                className="text-xs px-2 py-1 rounded bg-green-100 text-green-700 font-semibold hover:bg-green-200 transition-colors"
                                            >
                                                Yes
                                            </button>
                                            <button 
                                                onClick={() => handleFeedback(msg.id, false)} 
                                                className="text-xs px-2 py-1 rounded bg-red-100 text-red-700 font-semibold hover:bg-red-200 transition-colors"
                                            >
                                                No
                                            </button>
                                        </>
                                    ) : (
                                        <div className="flex items-center space-x-1">
                                            {msg.feedbackType === 'positive' ? (
                                                <>
                                                    <svg className="w-4 h-4 text-green-500" fill="currentColor" viewBox="0 0 20 20">
                                                        <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
                                                    </svg>
                                                    <p className="text-xs text-green-600 font-medium">Thanks for your feedback!</p>
                                                </>
                                            ) : (
                                                <>
                                                    <svg className="w-4 h-4 text-gray-500" fill="currentColor" viewBox="0 0 20 20">
                                                        <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                                                    </svg>
                                                    <p className="text-xs text-gray-600 font-medium">Thanks for your feedback!</p>
                                                </>
                                            )}
                                        </div>
                                    )}
                                </div>
                            )}
                        </div>
                    ))}
                    <div ref={messagesEndRef} />
                </div>
                
                <div className="p-4 bg-white border-t border-gray-200 flex-shrink-0">
                    <div className="flex items-center space-x-3">
                        <input
                            type="text"
                            value={input}
                            onChange={handleInputChange}
                            onKeyPress={(e) => e.key === 'Enter' && handleSubmit(e)}
                            placeholder="Ask about the Mylava app..."
                            className="flex-1 p-3 border border-gray-300 rounded-full focus:outline-none focus:ring-2 focus:ring-blue-500 transition-shadow"
                            disabled={isLoading}
                            autoComplete="off"
                        />
                        <button
                            onClick={handleSubmit}
                            className="p-3 bg-blue-500 text-white rounded-full font-semibold hover:bg-blue-600 disabled:bg-blue-300 disabled:cursor-not-allowed transition-colors focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2"
                            disabled={isLoading || !input.trim()}
                        >
                            <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="currentColor" viewBox="0 0 20 20">
                                <path d="M10.894 2.553a1 1 0 00-1.788 0l-7 14a1 1 0 001.169 1.409l5-1.429A1 1 0 009 15.571V11a1 1 0 112 0v4.571a1 1 0 00.725.962l5 1.428a1 1 0 001.17-1.408l-7-14z" />
                            </svg>
                        </button>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default App;