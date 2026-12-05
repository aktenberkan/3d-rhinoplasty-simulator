// Lets Node run the app's TypeScript modules directly: Vite resolves "./deform" to deform.ts,
// Node does not. Used with --import by npm run check:head (no extra dependency).
import { registerHooks } from 'node:module';

registerHooks({
  resolve(specifier, context, next) {
    try {
      return next(specifier, context);
    } catch (e) {
      if (specifier.startsWith('.') && !/\.[cm]?[jt]sx?$/.test(specifier)) return next(specifier + '.ts', context);
      throw e;
    }
  },
});
