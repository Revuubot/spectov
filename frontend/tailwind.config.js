import { TOKENS } from './src/styles/tokens.js';

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    // Override default Tailwind palette completely — ONLY Investigation Board tokens allowed
    colors: TOKENS.colors,
    boxShadow: TOKENS.shadows,
    fontFamily: {
      heading: TOKENS.fonts.heading,
      mono: TOKENS.fonts.mono,
    },
    extend: {
      borderWidth: {
        DEFAULT: '2px',
        2: '2px',
        3: '3px',
      },
    },
  },
  plugins: [],
};
