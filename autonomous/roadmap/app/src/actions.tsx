import { createContext, useContext } from "react";

/** What any piece of the page may ask of the whole page. */
export interface Actions {
  openCard: (id: string) => void;
  litCard: (id: string | null) => void;
  showStage: (n: number) => void;
  claimCard: (id: string) => void;
}
export const ActionsContext = createContext<Actions>({ openCard: () => {}, litCard: () => {}, showStage: () => {}, claimCard: () => {} });
export const useActions = (): Actions => useContext(ActionsContext);
