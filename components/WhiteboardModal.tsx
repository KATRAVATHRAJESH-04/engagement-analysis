'use client';

import React, { useRef, useState, useEffect, useCallback } from 'react';
import {
  X,
  Pencil,
  Eraser,
  Trash2,
  Download,
  Square,
  Minus,
} from 'lucide-react';
import { useWebRTC } from '@/providers/WebRTCContext';
import { cn } from '@/lib/utils';
import { WhiteboardDrawEvent } from '@/lib/webrtc-signaling';

const COLORS = [
  { name: 'White', hex: '#ffffff' },
  { name: 'Sky Blue', hex: '#38bdf8' },
  { name: 'Emerald Green', hex: '#34d399' },
  { name: 'Amber Yellow', hex: '#fbbf24' },
  { name: 'Rose Red', hex: '#f87171' },
  { name: 'Purple', hex: '#c084fc' },
];

const STROKE_SIZES = [
  { label: 'S', size: 2 },
  { label: 'M', size: 5 },
  { label: 'L', size: 10 },
];

interface WhiteboardModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const WhiteboardModal: React.FC<WhiteboardModalProps> = ({
  isOpen,
  onClose,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);

  const [currentColor, setCurrentColor] = useState('#38bdf8');
  const [currentSize, setCurrentSize] = useState(3);
  const [isEraser, setIsEraser] = useState(false);

  const { sendWhiteboardDraw, onWhiteboardEvent } = useWebRTC();

  // Draw stroke on local canvas
  const drawLine = useCallback(
    (
      prevX: number,
      prevY: number,
      currX: number,
      currY: number,
      color: string,
      size: number,
      eraser: boolean
    ) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.beginPath();
      ctx.moveTo(prevX * canvas.width, prevY * canvas.height);
      ctx.lineTo(currX * canvas.width, currY * canvas.height);

      if (eraser) {
        ctx.strokeStyle = '#0f172a'; // Match canvas dark background
        ctx.lineWidth = size * 3;
      } else {
        ctx.strokeStyle = color;
        ctx.lineWidth = size;
      }

      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.closePath();
    },
    []
  );

  const clearCanvas = useCallback((broadcast = true) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    if (broadcast) {
      sendWhiteboardDraw({
        prevX: 0,
        prevY: 0,
        currX: 0,
        currY: 0,
        color: '',
        size: 0,
        isEraser: false,
        clear: true,
      });
    }
  }, [sendWhiteboardDraw]);

  // Handle incoming strokes from remote peers
  useEffect(() => {
    const unsubscribe = onWhiteboardEvent((event: WhiteboardDrawEvent) => {
      if (event.clear) {
        clearCanvas(false);
      } else {
        drawLine(
          event.prevX,
          event.prevY,
          event.currX,
          event.currY,
          event.color,
          event.size,
          event.isEraser
        );
      }
    });

    return () => {
      unsubscribe();
    };
  }, [onWhiteboardEvent, drawLine, clearCanvas]);

  // Initialize canvas background when opened
  useEffect(() => {
    if (!isOpen) return;

    const timer = setTimeout(() => {
      const canvas = canvasRef.current;
      if (canvas) {
        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width;
        canvas.height = rect.height;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.fillStyle = '#0f172a';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
        }
      }
    }, 50);

    return () => clearTimeout(timer);
  }, [isOpen]);

  const getCoordinates = (e: React.MouseEvent<HTMLCanvasElement> | React.TouchEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();

    let clientX = 0;
    let clientY = 0;

    if ('touches' in e && e.touches.length > 0) {
      clientX = e.touches[0].clientX;
      clientY = e.touches[0].clientY;
    } else if ('clientX' in e) {
      clientX = e.clientX;
      clientY = e.clientY;
    }

    const x = (clientX - rect.left) / rect.width;
    const y = (clientY - rect.top) / rect.height;
    return { x: Math.max(0, Math.min(1, x)), y: Math.max(0, Math.min(1, y)) };
  };

  const startDrawing = (e: React.MouseEvent<HTMLCanvasElement> | React.TouchEvent<HTMLCanvasElement>) => {
    isDrawingRef.current = true;
    lastPointRef.current = getCoordinates(e);
  };

  const draw = (e: React.MouseEvent<HTMLCanvasElement> | React.TouchEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || !lastPointRef.current) return;
    const currentPoint = getCoordinates(e);

    drawLine(
      lastPointRef.current.x,
      lastPointRef.current.y,
      currentPoint.x,
      currentPoint.y,
      currentColor,
      currentSize,
      isEraser
    );

    // Broadcast stroke
    sendWhiteboardDraw({
      prevX: lastPointRef.current.x,
      prevY: lastPointRef.current.y,
      currX: currentPoint.x,
      currY: currentPoint.y,
      color: currentColor,
      size: currentSize,
      isEraser,
    });

    lastPointRef.current = currentPoint;
  };

  const stopDrawing = () => {
    isDrawingRef.current = false;
    lastPointRef.current = null;
  };

  const exportAsImage = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dataUrl = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `whiteboard-${new Date().toISOString().slice(0, 10)}.png`;
    a.click();
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-md p-3 sm:p-6 animate-in fade-in duration-200">
      <div className="flex h-full max-h-[90vh] w-full max-w-5xl flex-col rounded-3xl border border-dark-3 bg-dark-1 shadow-2xl overflow-hidden">
        {/* Whiteboard Header & Controls */}
        <div className="flex items-center justify-between border-b border-dark-3 px-5 py-3 bg-dark-2/80 flex-wrap gap-2">
          <div className="flex items-center gap-3">
            <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-blue-600 text-white font-bold text-sm shadow-md">
              🎨
            </span>
            <div>
              <h3 className="font-bold text-white text-sm">Collaborative Whiteboard</h3>
              <p className="text-[11px] text-slate-400">All participants can draw together in real time</p>
            </div>
          </div>

          {/* Tools */}
          <div className="flex items-center gap-3 flex-wrap">
            {/* Pen / Eraser Toggle */}
            <div className="flex items-center rounded-xl bg-dark-3 p-1 border border-dark-4">
              <button
                onClick={() => setIsEraser(false)}
                className={cn(
                  'flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors',
                  !isEraser ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-400 hover:text-white'
                )}
                title="Pen tool"
              >
                <Pencil size={13} />
                <span>Pen</span>
              </button>
              <button
                onClick={() => setIsEraser(true)}
                className={cn(
                  'flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors',
                  isEraser ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-400 hover:text-white'
                )}
                title="Eraser tool"
              >
                <Eraser size={13} />
                <span>Eraser</span>
              </button>
            </div>

            {/* Colors */}
            {!isEraser && (
              <div className="flex items-center gap-1.5 bg-dark-3 px-2 py-1 rounded-xl border border-dark-4">
                {COLORS.map((c) => (
                  <button
                    key={c.hex}
                    onClick={() => setCurrentColor(c.hex)}
                    className={cn(
                      'h-5 w-5 rounded-full transition-transform',
                      currentColor === c.hex && 'ring-2 ring-white ring-offset-2 ring-offset-dark-3 scale-110'
                    )}
                    style={{ backgroundColor: c.hex }}
                    title={c.name}
                  />
                ))}
              </div>
            )}

            {/* Sizes */}
            <div className="flex items-center rounded-xl bg-dark-3 p-1 border border-dark-4 gap-1">
              {STROKE_SIZES.map((s) => (
                <button
                  key={s.size}
                  onClick={() => setCurrentSize(s.size)}
                  className={cn(
                    'h-6 w-6 rounded-lg text-xs font-bold transition-colors flex items-center justify-center',
                    currentSize === s.size ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
                  )}
                >
                  {s.label}
                </button>
              ))}
            </div>

            {/* Clear button */}
            <button
              onClick={() => clearCanvas(true)}
              className="flex items-center gap-1 rounded-xl bg-dark-3 px-2.5 py-1.5 text-xs text-slate-300 hover:text-red-400 hover:bg-red-500/10 transition-colors border border-dark-4"
              title="Clear entire whiteboard"
            >
              <Trash2 size={13} />
              <span>Clear</span>
            </button>

            {/* Export */}
            <button
              onClick={exportAsImage}
              className="flex items-center gap-1 rounded-xl bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500 transition-colors shadow-md"
              title="Download whiteboard as PNG"
            >
              <Download size={13} />
              <span>Export</span>
            </button>

            {/* Close */}
            <button
              onClick={onClose}
              className="flex h-8 w-8 items-center justify-center rounded-xl bg-dark-3 text-slate-400 hover:text-white hover:bg-dark-4 transition-colors"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        {/* Canvas Area */}
        <div className="relative flex-1 bg-slate-900 overflow-hidden cursor-crosshair">
          <canvas
            ref={canvasRef}
            onMouseDown={startDrawing}
            onMouseMove={draw}
            onMouseUp={stopDrawing}
            onMouseLeave={stopDrawing}
            onTouchStart={startDrawing}
            onTouchMove={draw}
            onTouchEnd={stopDrawing}
            className="h-full w-full touch-none"
          />
        </div>
      </div>
    </div>
  );
};

export default WhiteboardModal;
