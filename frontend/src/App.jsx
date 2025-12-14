import React, { useState, useRef, useEffect } from 'react';
import { Send, Upload, FileText, Trash2, Settings, Brain, Database, Zap, MessageSquare, File, CheckCircle, XCircle, Loader2, Info, Sparkles, Bot, User, X, Plus } from 'lucide-react';
import 'bootstrap/dist/css/bootstrap.min.css';
import './styles.css';

const API_BASE_URL = 'http://127.0.0.1:8000';

export default function RAGChatbot() {
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [usePdfOnly, setUsePdfOnly] = useState(false);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.35);
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [collectionInfo, setCollectionInfo] = useState(null);
  const [healthStatus, setHealthStatus] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);
  const dropZoneRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    fetchHealthStatus();
    fetchCollectionInfo();
    fetchPdfList();
  }, []);
  
  useEffect(() => {
    if (usePdfOnly && similarityThreshold > 0.4) {
      setSimilarityThreshold(0.35);
    }
  }, [usePdfOnly]);

  const fetchHealthStatus = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/health`);
      const data = await response.json();
      setHealthStatus(data);
    } catch (error) {
      console.error('Error fetching health status:', error);
    }
  };

  const fetchCollectionInfo = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/collection-info`);
      const data = await response.json();
      setCollectionInfo(data);
    } catch (error) {
      console.error('Error fetching collection info:', error);
    }
  };

  const fetchPdfList = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/list-pdfs`);
      const data = await response.json();
      setUploadedFiles(data.pdf_files || []);
    } catch (error) {
      console.error('Error fetching PDF list:', error);
    }
  };

  const handleSendMessage = async () => {
    if (!inputMessage.trim() || isLoading) return;

    const userMessage = {
      role: 'user',
      content: inputMessage,
      timestamp: new Date().toISOString()
    };

    setMessages(prev => [...prev, userMessage]);
    setInputMessage('');
    setIsLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: inputMessage,
          use_pdf_only: usePdfOnly,
          similarity_threshold: similarityThreshold
        })
      });

      const data = await response.json();

      const assistantMessage = {
        role: 'assistant',
        content: data.answer,
        source_type: data.source_type,
        sources: data.sources || [],
        similarity_scores: data.similarity_scores || [],
        timestamp: new Date().toISOString()
      };

      setMessages(prev => [...prev, assistantMessage]);
    } catch (error) {
      const errorMessage = {
        role: 'assistant',
        content: 'Sorry, I encountered an error processing your request. Please try again.',
        error: true,
        timestamp: new Date().toISOString()
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleFileUpload = async (files) => {
    if (files.length === 0) return;

    setIsUploading(true);

    for (const file of files) {
      if (!file.name.toLowerCase().endsWith('.pdf')) {
        alert('Only PDF files are allowed');
        continue;
      }

      const formData = new FormData();
      formData.append('file', file);

      try {
        const response = await fetch(`${API_BASE_URL}/upload-pdf`, {
          method: 'POST',
          body: formData
        });

        const data = await response.json();
        
        if (response.ok) {
          setMessages(prev => [...prev, {
            role: 'system',
            content: `✓ Uploaded "${data.filename}" - ${data.chunks_created} chunks created`,
            timestamp: new Date().toISOString()
          }]);
          await fetchPdfList();
          await fetchCollectionInfo();
        }
      } catch (error) {
        setMessages(prev => [...prev, {
          role: 'system',
          content: `✗ Error uploading ${file.name}`,
          error: true,
          timestamp: new Date().toISOString()
        }]);
      }
    }

    setIsUploading(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const files = Array.from(e.dataTransfer.files);
    handleFileUpload(files);
  };

  const handleClearCollection = async () => {
    if (!window.confirm('Clear all documents from the knowledge base?')) return;

    try {
      await fetch(`${API_BASE_URL}/clear-collection`, { method: 'POST' });
      setMessages(prev => [...prev, {
        role: 'system',
        content: '✓ Knowledge base cleared',
        timestamp: new Date().toISOString()
      }]);
      await fetchCollectionInfo();
      await fetchPdfList();
    } catch (error) {
      alert('Error clearing collection');
    }
  };

  /* COMMENTED OUT FOR FUTURE USE - Source type helpers
  const getSourceTypeColor = (sourceType) => {
    switch (sourceType) {
      case 'pdf': return 'source-pdf';
      case 'gemini': return 'source-gemini';
      case 'hybrid': return 'source-hybrid';
      default: return 'source-default';
    }
  };

  const getSourceTypeIcon = (sourceType) => {
    switch (sourceType) {
      case 'pdf': return <FileText size={12} />;
      case 'gemini': return <Sparkles size={12} />;
      case 'hybrid': return <Zap size={12} />;
      default: return <MessageSquare size={12} />;
    }
  };
  */

  return (
    <>
      <div className="animated-bg"></div>

      <div className="main-content">
        {/* Top Bar */}
        <div className="top-bar">
          <div className="container-fluid px-4 py-3">
            <div className="d-flex align-items-center justify-content-between">
              <div className="d-flex align-items-center gap-3">
                <div className="brand-icon">
                  <div className="brand-icon-blur"></div>
                  <div className="brand-icon-inner">
                    <Brain size={28} />
                  </div>
                </div>
                <div>
                  <h1 className="h3 mb-1 gradient-text fw-bold">AI Document Search</h1>
                  <p className="small text-secondary mb-0">Advanced RAG • Vector Search • AI Intelligence</p>
                </div>
              </div>
              
              {healthStatus && (
                <div className="d-flex align-items-center gap-3">
                  <div className="status-badge d-flex align-items-center gap-2">
                    <div className={`status-dot ${healthStatus.components.qdrant === 'connected' ? 'online' : 'offline'}`}></div>
                    <span className="small text-secondary text-uppercase" style={{fontSize: '11px', letterSpacing: '0.5px'}}>
                      {healthStatus.components.qdrant === 'connected' ? 'Online' : 'Offline'}
                    </span>
                  </div>
                  <div className="status-badge d-flex align-items-center gap-2">
                    <Database size={16} className="text-info" />
                    <span className="small text-light">{collectionInfo?.points_count || 0}</span>
                    <span className="small text-secondary">vectors</span>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="container-fluid px-4 py-4">
          <div className="row g-4">
            {/* Left Sidebar - File Management */}
            <div className="col-lg-3">
              {/* Drop Zone */}
              <div 
                className={`drop-zone mb-4 ${isDragging ? 'dragging' : ''}`}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                ref={dropZoneRef}
              >
                <div className="drop-zone-blur"></div>
                <div className="drop-zone-inner">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf"
                    multiple
                    onChange={(e) => handleFileUpload(Array.from(e.target.files))}
                    className="d-none"
                  />
                  
                  <div className="text-center">
                    <div className="upload-icon-container mb-4">
                      <div className="upload-icon-blur"></div>
                      <div className="upload-icon-inner">
                        <Upload size={40} className="text-info" />
                      </div>
                    </div>
                    
                    <h5 className="text-light mb-2">Upload Documents</h5>
                    <p className="small text-secondary mb-4">Drag & drop PDFs here</p>

                    <button
                      onClick={() => fileInputRef.current?.click()}
                      disabled={isUploading}
                      className="btn btn-gradient w-100 py-3 rounded-3 d-flex align-items-center justify-content-center gap-2"
                    >
                      {isUploading ? (
                        <>
                          <Loader2 size={20} className="spinner-border spinner-border-sm" />
                          <span>Processing...</span>
                        </>
                      ) : (
                        <>
                          <Plus size={20} />
                          <span>Select Files</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>
              </div>

              {/* Uploaded Files */}
              <div className="card-custom p-4">
                <div className="d-flex align-items-center justify-content-between mb-3">
                  <div className="d-flex align-items-center gap-2">
                    <FileText size={20} className="text-info" />
                    <h6 className="mb-0 text-light">Knowledge Base</h6>
                  </div>
                  {uploadedFiles.length > 0 && (
                    <button
                      onClick={handleClearCollection}
                      className="btn btn-sm btn-link text-secondary p-1"
                      style={{textDecoration: 'none'}}
                    >
                      <Trash2 size={16} />
                    </button>
                  )}
                </div>

                <div className="file-list-container">
                  {uploadedFiles.length === 0 ? (
                    <div className="text-center py-5">
                      <File size={32} className="text-secondary opacity-50 mb-2" />
                      <p className="small text-secondary mb-0">No documents uploaded</p>
                    </div>
                  ) : (
                    <div className="d-flex flex-column gap-2">
                      {uploadedFiles.map((file, idx) => (
                        <div key={idx} className="file-item d-flex align-items-center gap-3">
                          <div className="file-icon-box">
                            <File size={16} className="text-info" />
                          </div>
                          <span className="small text-light text-truncate flex-grow-1">{file}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Center - Chat Area */}
            <div className="col-lg-6">
              <div className="chat-container">
                {/* Chat Header */}
                <div className="chat-header">
                  <div className="d-flex align-items-center justify-content-between">
                    <div className="d-flex align-items-center gap-3">
                      <div className="message-avatar assistant">
                        <MessageSquare size={20} />
                      </div>
                      <div>
                        <h6 className="mb-0 text-light">AI Assistant</h6>
                        <p className="small text-secondary mb-0">Powered by Gemini 2.5 Flash</p>
                      </div>
                    </div>
                    {/* COMMENTED OUT FOR FUTURE USE - Mode Badge
                    <div className={`mode-badge ${usePdfOnly ? 'pdf' : 'hybrid'}`}>
                      {usePdfOnly ? 'PDF Mode' : 'Hybrid Mode'}
                    </div>
                    */}
                  </div>
                </div>

                {/* Messages */}
                <div className="messages-container">
                  {messages.length === 0 && (
                    <div className="empty-state">
                      <div className="text-center" style={{maxWidth: '500px'}}>
                        <div className="empty-state-icon mb-4">
                          <div className="empty-state-icon-blur"></div>
                          <div className="empty-state-icon-inner">
                            <Bot size={64} className="text-info" />
                          </div>
                        </div>
                        <h4 className="text-light mb-3">Ready to Assist</h4>
                        <p className="text-secondary" style={{lineHeight: '1.6'}}>
                          Upload documents and ask questions. I'll search through your knowledge base and provide accurate answers.
                        </p>
                      </div>
                    </div>
                  )}

                  {messages.map((message, idx) => (
                    <div key={idx} className={`message-wrapper ${message.role}`}>
                      {/* Avatar */}
                      <div className={`message-avatar ${message.role} ${message.error ? 'error' : ''}`}>
                        {message.role === 'user' ? (
                          <User size={20} />
                        ) : message.role === 'system' ? (
                          message.error ? <X size={20} className="text-danger" /> : <CheckCircle size={20} className="text-success" />
                        ) : (
                          <Bot size={20} />
                        )}
                      </div>

                      {/* Message Content */}
                      <div className="message-content">
                        <div className={`message-bubble ${message.role} ${message.error ? 'error' : ''}`}>
                          <p className="mb-0" style={{whiteSpace: 'pre-wrap'}}>{message.content}</p>
                          
                          {/* COMMENTED OUT FOR FUTURE USE - Source Type Badge
                          {message.source_type && (
                            <div className="mt-3 pt-3" style={{borderTop: '1px solid rgba(55, 65, 81, 0.5)'}}>
                              <div className="d-flex gap-2">
                                <div className={`source-badge ${getSourceTypeColor(message.source_type)}`}>
                                  {getSourceTypeIcon(message.source_type)}
                                  <span>{message.source_type}</span>
                                </div>
                              </div>
                            </div>
                          )}
                          */}

                          {message.sources && message.sources.length > 0 && (
                            <div className="sources-list">
                              <div className="d-flex align-items-center gap-2 mb-3">
                                <Info size={12} className="text-secondary" />
                                <span className="small text-secondary text-uppercase" style={{fontSize: '11px', letterSpacing: '0.5px'}}>
                                  {message.sources.length} Sources
                                </span>
                              </div>
                              {message.sources.map((source, sidx) => (
                                <div key={sidx} className="source-item">
                                  <div className="d-flex align-items-center justify-content-between mb-2">
                                    <span className="small text-info text-truncate">{source.filename}</span>
                                    <span className="small text-secondary ms-2">p.{source.page}</span>
                                  </div>
                                  {message.similarity_scores[sidx] && (
                                    <div className="d-flex align-items-center gap-2">
                                      <div className="similarity-bar flex-grow-1">
                                        <div
                                          className="similarity-fill"
                                          style={{ width: `${message.similarity_scores[sidx] * 100}%` }}
                                        ></div>
                                      </div>
                                      <span className="small text-secondary" style={{minWidth: '40px', textAlign: 'right', fontFamily: 'monospace'}}>
                                        {(message.similarity_scores[sidx] * 100).toFixed(0)}%
                                      </span>
                                    </div>
                                  )}
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  ))}

                  {isLoading && (
                    <div className="message-wrapper assistant">
                      <div className="message-avatar assistant">
                        <Bot size={20} />
                      </div>
                      <div className="message-content">
                        <div className="message-bubble assistant">
                          <div className="d-flex align-items-center gap-3">
                            <Loader2 size={20} className="text-info" style={{animation: 'spin 1s linear infinite'}} />
                            <span className="text-secondary">Analyzing documents...</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  <div ref={messagesEndRef} />
                </div>

                {/* Input Area */}
                <div className="chat-input-area">
                  <div className="d-flex gap-3">
                    <input
                      type="text"
                      value={inputMessage}
                      onChange={(e) => setInputMessage(e.target.value)}
                      onKeyPress={(e) => e.key === 'Enter' && !e.shiftKey && handleSendMessage()}
                      placeholder="Ask anything about your documents..."
                      className="chat-input"
                      disabled={isLoading}
                    />
                    <button
                      onClick={handleSendMessage}
                      disabled={isLoading || !inputMessage.trim()}
                      className="btn-send"
                    >
                      <Send size={20} />
                    </button>
                  </div>
                </div>
              </div>
            </div>

            {/* Right Sidebar - Controls */}
            <div className="col-lg-3">
              {/* COMMENTED OUT FOR FUTURE USE - Search Controls Panel
              <div className="settings-panel mb-4">
                <div className="d-flex align-items-center gap-2 mb-4">
                  <Settings size={20} className="text-primary" />
                  <h6 className="mb-0 text-light">Search Controls</h6>
                </div>

                <div className="mb-4">
                  <div className="d-flex align-items-center justify-content-between mb-3">
                    <div>
                      <label className="small fw-medium text-light mb-1">PDF Only Mode</label>
                      <p className="small text-secondary mb-0" style={{fontSize: '11px'}}>Restrict to uploaded docs</p>
                    </div>
                    <div
                      className={`toggle-switch ${usePdfOnly ? 'on' : 'off'}`}
                      onClick={() => setUsePdfOnly(!usePdfOnly)}
                    >
                      <div className="toggle-thumb"></div>
                    </div>
                  </div>
                </div>

                <div>
                  <div className="d-flex align-items-center justify-content-between mb-3">
                    <label className="small fw-medium text-light">Similarity Threshold</label>
                    <div className="px-3 py-1 bg-dark border border-secondary rounded">
                      <span className="small text-info" style={{fontFamily: 'monospace'}}>{similarityThreshold.toFixed(2)}</span>
                    </div>
                  </div>
                  <div className="position-relative mb-2">
                    <input
                      type="range"
                      min="0.3"
                      max="0.9"
                      step="0.05"
                      value={similarityThreshold}
                      onChange={(e) => setSimilarityThreshold(parseFloat(e.target.value))}
                      className="range-input"
                    />
                    <div 
                      className="range-progress"
                      style={{ width: `${((similarityThreshold - 0.3) / 0.6) * 100}%` }}
                    />
                  </div>
                  <div className="d-flex justify-content-between">
                    <span className="small text-secondary">Broad</span>
                    <span className="small text-secondary">Precise</span>
                  </div>
                </div>
              </div>
              */}

              {/* Stats */}
              {collectionInfo && (
                <div className="settings-panel mb-4">
                  <div className="d-flex align-items-center gap-2 mb-4">
                    <Database size={20} className="text-success" />
                    <h6 className="mb-0 text-light">Vector Database</h6>
                  </div>
                  
                  <div className="mb-3">
                    <div className="stat-card d-flex align-items-center justify-content-between">
                      <div>
                        <p className="small text-secondary text-uppercase mb-1" style={{fontSize: '11px', letterSpacing: '0.5px'}}>Documents</p>
                        <h4 className="mb-0 text-light">{collectionInfo.points_count}</h4>
                      </div>
                      <div className="stat-icon-box">
                        <FileText size={24} className="text-info" />
                      </div>
                    </div>
                  </div>
                  
                  <div className="mb-3">
                    <div className="stat-card d-flex align-items-center justify-content-between">
                      <div>
                        <p className="small text-secondary text-uppercase mb-1" style={{fontSize: '11px', letterSpacing: '0.5px'}}>Vectors</p>
                        <h4 className="mb-0 text-light">{collectionInfo.vectors_count}</h4>
                      </div>
                      <div className="stat-icon-box" style={{background: 'rgba(168, 85, 247, 0.1)'}}>
                        <Zap size={24} className="text-primary" />
                      </div>
                    </div>
                  </div>

                  <div className="p-3 rounded-3" style={{background: 'linear-gradient(135deg, rgba(52, 211, 153, 0.05), rgba(20, 184, 166, 0.05))', border: '1px solid rgba(52, 211, 153, 0.2)'}}>
                    <div className="d-flex align-items-center justify-content-between">
                      <span className="small text-secondary text-uppercase" style={{fontSize: '11px', letterSpacing: '0.5px'}}>Status</span>
                      <span className="small fw-medium text-success">{collectionInfo.status}</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Info Card */}
              <div className="info-card">
                <div className="d-flex align-items-start gap-3">
                  <div className="info-icon-box">
                    <Sparkles size={20} className="text-info" />
                  </div>
                  <div>
                    <h6 className="text-light mb-2">Pro Tip</h6>
                    <p className="small text-secondary mb-0" style={{lineHeight: '1.6'}}>
                      Upload your documents and ask questions. The AI will search through your knowledge base to provide accurate answers.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}