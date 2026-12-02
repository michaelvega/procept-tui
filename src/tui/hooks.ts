import { useEffect, useState, useSyncExternalStore } from 'react';
import { useStdout } from 'ink';
import type { AppState, Controller } from './controller.js';

export function useControllerState(c: Controller): AppState {
  return useSyncExternalStore(
    (cb) => {
      c.on('change', cb);
      return () => {
        c.off('change', cb);
      };
    },
    () => c.state,
  );
}

export function useTerminalSize() {
  const { stdout } = useStdout();
  const get = () => ({ columns: stdout.columns || 80, rows: stdout.rows || 24 });
  const [size, setSize] = useState(get);
  useEffect(() => {
    const onResize = () => setSize(get());
    stdout.on('resize', onResize);
    return () => {
      stdout.off('resize', onResize);
    };
  }, [stdout]);
  return size;
}
