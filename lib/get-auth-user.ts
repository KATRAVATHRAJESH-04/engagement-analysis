import { NextRequest } from 'next/server';
import { cookies } from 'next/headers';
import { verifyToken, TokenPayload } from '@/lib/jwt';

export function getTokenFromRequest(req?: NextRequest): string | null {
  if (req) {
    const header = req.headers.get('authorization');
    if (header?.startsWith('Bearer ')) {
      return header.slice(7).trim() || null;
    }
    return req.cookies.get('auth_token')?.value || null;
  }

  const cookieStore = cookies();
  return cookieStore.get('auth_token')?.value || null;
}

export function getAuthUserFromRequest(req?: NextRequest): TokenPayload | null {
  const token = getTokenFromRequest(req);
  if (!token) return null;
  return verifyToken(token);
}

export function getTokenFromHeaders(): string | null {
  return getTokenFromRequest();
}
