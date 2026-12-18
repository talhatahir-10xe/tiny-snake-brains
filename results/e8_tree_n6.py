def move(x):  # x: dict of input name -> value; returns 'left' | 'straight' | 'right'
    if x['danger_F'] <= 0.500:
        if x['food_dist'] <= 0.150:
            if x['food_side'] <= 0.100:
                return 'straight'
            else:
                if x['wall_dist_F'] <= 0.300:
                    return 'straight'
                else:
                    if x['view_r-1_c-1'] <= 0.500:
                        return 'straight'
                    else:
                        if x['view_r-1_c+2'] <= 0.500:
                            if x['view_r+1_c+2'] <= 0.500:
                                if x['hunger'] <= 0.174:
                                    if x['length_frac'] <= 0.292:
                                        return 'straight'
                                    else:
                                        if x['length_frac'] <= 0.486:
                                            if x['hunger'] <= 0.049:
                                                return 'straight'
                                            else:
                                                return 'right'
                                        else:
                                            if x['tail_dist'] <= 0.150:
                                                return 'right'
                                            else:
                                                if x['tail_fwd'] <= 0.500:
                                                    return 'straight'
                                                else:
                                                    return 'right'
                                else:
                                    if x['view_r-2_c+1'] <= 0.500:
                                        if x['length_frac'] <= 0.264:
                                            if x['hunger'] <= 0.285:
                                                if x['view_r+2_c+2'] <= 0.500:
                                                    return 'right'
                                                else:
                                                    return 'straight'
                                            else:
                                                return 'right'
                                        else:
                                            return 'right'
                                    else:
                                        if x['tail_side'] <= 0.300:
                                            if x['body_dist_F'] <= 0.300:
                                                return 'right'
                                            else:
                                                return 'right'
                                        else:
                                            return 'straight'
                            else:
                                if x['hunger'] <= 0.063:
                                    if x['view_r-2_c+1'] <= 0.500:
                                        if x['length_frac'] <= 0.236:
                                            return 'straight'
                                        else:
                                            return 'right'
                                    else:
                                        if x['tail_dist'] <= 0.150:
                                            return 'right'
                                        else:
                                            return 'straight'
                                else:
                                    return 'right'
                        else:
                            if x['space_F'] <= 0.261:
                                return 'right'
                            else:
                                return 'straight'
        else:
            if x['food_fwd'] <= 0.100:
                if x['view_r-2_c+1'] <= 0.500:
                    if x['view_r-1_c+2'] <= 0.500:
                        if x['view_r+1_c+2'] <= 0.500:
                            if x['hunger'] <= 0.243:
                                if x['length_frac'] <= 0.264:
                                    if x['hunger'] <= 0.174:
                                        return 'straight'
                                    else:
                                        if x['food_side'] <= 0.500:
                                            return 'straight'
                                        else:
                                            return 'straight'
                                else:
                                    if x['view_r+2_c+1'] <= 0.500:
                                        if x['food_dist'] <= 0.250:
                                            if x['wall_dist_L'] <= 0.100:
                                                if x['hunger'] <= 0.104:
                                                    if x['tail_fwd'] <= 0.100:
                                                        return 'straight'
                                                    else:
                                                        return 'right'
                                                else:
                                                    return 'right'
                                            else:
                                                return 'straight'
                                        else:
                                            if x['length_frac'] <= 0.375:
                                                return 'straight'
                                            else:
                                                if x['tail_dist'] <= 0.450:
                                                    return 'straight'
                                                else:
                                                    if x['hunger'] <= 0.049:
                                                        return 'straight'
                                                    else:
                                                        return 'right'
                                    else:
                                        return 'straight'
                            else:
                                if x['space_L'] <= 0.583:
                                    if x['view_r+2_c+2'] <= 0.500:
                                        if x['food_side'] <= 0.500:
                                            return 'right'
                                        else:
                                            if x['length_frac'] <= 0.264:
                                                if x['hunger'] <= 0.340:
                                                    return 'straight'
                                                else:
                                                    return 'right'
                                            else:
                                                return 'right'
                                    else:
                                        if x['tail_fwd'] <= 0.300:
                                            return 'straight'
                                        else:
                                            return 'right'
                                else:
                                    return 'straight'
                        else:
                            if x['food_is_R'] <= 0.500:
                                return 'straight'
                            else:
                                if x['tail_fwd'] <= 0.100:
                                    if x['hunger'] <= 0.174:
                                        if x['food_side'] <= 0.500:
                                            return 'right'
                                        else:
                                            if x['space_R'] <= 0.762:
                                                if x['tail_side'] <= 0.500:
                                                    return 'straight'
                                                else:
                                                    return 'right'
                                            else:
                                                return 'straight'
                                    else:
                                        if x['body_dist_R'] <= 0.500:
                                            return 'straight'
                                        else:
                                            return 'right'
                                else:
                                    if x['tail_reach_R'] <= 0.500:
                                        return 'straight'
                                    else:
                                        if x['view_r-1_c-1'] <= 0.500:
                                            return 'straight'
                                        else:
                                            return 'right'
                    else:
                        return 'straight'
                else:
                    if x['view_r-1_c+0'] <= 0.500:
                        if x['hunger'] <= 0.312:
                            return 'straight'
                        else:
                            if x['tail_fwd'] <= 0.300:
                                return 'straight'
                            else:
                                if x['danger_R'] <= 0.500:
                                    if x['view_r+1_c+2'] <= 0.500:
                                        return 'straight'
                                    else:
                                        return 'right'
                                else:
                                    return 'straight'
                    else:
                        if x['view_r-1_c+1'] <= 0.500:
                            if x['space_R'] <= 0.134:
                                return 'straight'
                            else:
                                return 'right'
                        else:
                            return 'straight'
            else:
                return 'straight'
    else:
        if x['tail_reach_R'] <= 0.500:
            return 'left'
        else:
            return 'right'
