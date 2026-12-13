import { Request, Response, NextFunction } from 'express';
import { readBearerToken, verifyAccessToken, AuthUser } from './verifyUser';

declare global {
  namespace Express {
    interface Request {
      authUser?: AuthUser;
    }
  }
}

export async function requireAuth(req: Request, res: Response, next: NextFunction): Promise<void> {
  const token = readBearerToken(req.headers.authorization);
  const user = await verifyAccessToken(token);
  if (!user) {
    res.status(401).json({ error: 'Unauthorized' });
    return;
  }
  req.authUser = user;
  next();
}
