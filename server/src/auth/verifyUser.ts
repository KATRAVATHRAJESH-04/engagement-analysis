export interface AuthUser {
  id: string;
  username: string;
  email?: string;
}

const CLIENT_URL = process.env.CLIENT_URL || 'http://localhost:3000';

export function readBearerToken(header?: string): string | undefined {
  if (!header || typeof header !== 'string') return undefined;
  const match = header.match(/^Bearer\s+(.+)$/i);
  return match?.[1]?.trim();
}

export async function verifyAccessToken(token?: string): Promise<AuthUser | null> {
  if (!token) return null;

  try {
    const response = await fetch(`${CLIENT_URL}/api/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(4000),
    });
    if (!response.ok) return null;

    const data = (await response.json()) as { user?: { id?: string; username?: string; email?: string } };
    if (!data?.user?.id) return null;

    return {
      id: data.user.id,
      username: data.user.username || 'Participant',
      email: data.user.email,
    };
  } catch {
    return null;
  }
}
