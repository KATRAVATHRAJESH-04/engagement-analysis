'use server';

export const tokenProvider = async (userId: string) => {
  if (!userId) throw new Error('User ID is required');
  return `token_${userId}_${Date.now()}`;
};
