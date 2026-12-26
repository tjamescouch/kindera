let autoFlushKvOnSleep = false;

export function getAutoFlushKvOnSleep(): boolean {
  return autoFlushKvOnSleep;
}

export function setAutoFlushKvOnSleep(enabled: boolean): boolean {
  autoFlushKvOnSleep = Boolean(enabled);
  return autoFlushKvOnSleep;
}
