def move(x):  # x: dict of input name -> value; returns 'left' | 'straight' | 'right'
    if x['tail_reach_F'] <= 0.500:
        if x['tail_reach_R'] <= 0.500:
            return 'left'
        else:
            if x['view_r-1_c+0'] <= 0.500:
                if x['tail_reach_L'] <= 0.500:
                    return 'right'
                else:
                    return 'left'
            else:
                return 'right'
    else:
        if x['hunger'] <= 0.230:
            if x['view_r-1_c+0'] <= 0.500:
                if x['view_r+0_c-1'] <= 0.500:
                    if x['hunger'] <= 0.043:
                        return 'straight'
                    else:
                        if x['view_r-1_c+2'] <= 0.500:
                            if x['food_is_F'] <= 0.500:
                                if x['tail_reach_R'] <= 0.500:
                                    return 'straight'
                                else:
                                    return 'right'
                            else:
                                return 'straight'
                        else:
                            return 'straight'
                else:
                    return 'straight'
            else:
                if x['view_r-1_c+1'] <= 0.500:
                    if x['food_is_F'] <= 0.500:
                        if x['tail_reach_R'] <= 0.500:
                            return 'straight'
                        else:
                            if x['view_r-1_c+2'] <= 0.500:
                                return 'right'
                            else:
                                if x['tail_reach_L'] <= 0.500:
                                    if x['hunger'] <= 0.145:
                                        return 'straight'
                                    else:
                                        return 'right'
                                else:
                                    return 'right'
                    else:
                        return 'straight'
                else:
                    return 'straight'
        else:
            if x['food_is_F'] <= 0.500:
                if x['tail_reach_R'] <= 0.500:
                    if x['hunger'] <= 0.816:
                        return 'straight'
                    else:
                        if x['tail_reach_L'] <= 0.500:
                            return 'straight'
                        else:
                            return 'left'
                else:
                    if x['view_r-1_c+2'] <= 0.500:
                        return 'right'
                    else:
                        if x['view_r-1_c+0'] <= 0.500:
                            if x['view_r+0_c-1'] <= 0.500:
                                if x['hunger'] <= 0.277:
                                    return 'straight'
                                else:
                                    if x['view_r-1_c+1'] <= 0.500:
                                        return 'right'
                                    else:
                                        if x['hunger'] <= 0.418:
                                            return 'straight'
                                        else:
                                            return 'right'
                            else:
                                if x['hunger'] <= 0.465:
                                    return 'straight'
                                else:
                                    if x['view_r-1_c+1'] <= 0.500:
                                        return 'right'
                                    else:
                                        if x['hunger'] <= 0.598:
                                            return 'straight'
                                        else:
                                            return 'right'
                        else:
                            if x['hunger'] <= 0.277:
                                return 'right'
                            else:
                                return 'right'
            else:
                return 'straight'
