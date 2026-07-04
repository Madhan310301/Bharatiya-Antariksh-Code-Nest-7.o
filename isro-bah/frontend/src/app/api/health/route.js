export const dynamic = 'force-dynamic';

import { NextResponse } from 'next/server';

const BACKEND_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/**
 * GET /api/health
 *
 * Proxies to the FastAPI backend's GET /api/health endpoint.
 * Returns backend health status or a clear error if the backend is unreachable.
 */
export async function GET() {
  try {
    const response = await fetch(`${BACKEND_URL}/api/health`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
      cache: 'no-store',
      // Short timeout — health checks should be fast
      signal: AbortSignal.timeout(5000),
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => 'Unknown error');
      return NextResponse.json(
        {
          connected: true,
          healthy: false,
          status: 'error',
          detail: `Backend returned ${response.status}: ${errorText}`,
          backendUrl: BACKEND_URL,
        },
        { status: response.status }
      );
    }

    const data = await response.json();
    return NextResponse.json({
      ...data,
      connected: true,
      healthy: true,
      backendUrl: BACKEND_URL,
    });
  } catch (error) {
    // Backend is unreachable
    return NextResponse.json(
      {
        connected: false,
        healthy: false,
        status: 'unreachable',
        detail: `Cannot reach backend at ${BACKEND_URL}: ${error.message}`,
        backendUrl: BACKEND_URL,
      },
      { status: 502 }
    );
  }
}
